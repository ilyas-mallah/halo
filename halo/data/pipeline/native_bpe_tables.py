"""The flat arrays the native encoder is opened from, built from a tokenizer.json of a split grammar it covers,
and their copy saved beside the library."""

import hashlib
import json
import operator
import os
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

# The split grammars the scanner implements, keyed by the exact pattern: (style, contractions, longest digit run).
CASED_WORDS, LETTER_RUNS = 0, 1  # the styles of native_bpe.c
ADDED_BUCKETS = 65537  # one offset per first two bytes, and the end
UPPERS = r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]"
LOWERS = r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]"
_LEAD = r"[^\r\n\p{L}\p{N}]?"
_CONTRACTION = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
_TAIL = r" ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"  # LETTER_RUNS drops the slash
GRAMMARS = {
    **{
        f"{_LEAD}{UPPERS}*{LOWERS}+{suffix}|{_LEAD}{UPPERS}+{LOWERS}*{suffix}|{digits}|{_TAIL}": (
            CASED_WORDS,
            int(bool(suffix)),
            n,
        )
        for suffix, digits, n in ((_CONTRACTION, r"\p{N}{1,3}", 3), ("", r"\p{N}", 1))
    },
    rf"{_CONTRACTION[:-1]}|{_LEAD}\p{{L}}+|\p{{N}}|{_TAIL.replace('/', '')}": (LETTER_RUNS, 1, 1),
}


def grammar(spec: dict) -> tuple[tuple[int, int, int], bool] | None:
    """Returns the exact scanner settings and NFC flag for supported tokenizers."""
    model = spec.get("model") or {}
    added, normalizer = spec.get("added_tokens", ()), spec.get("normalizer")
    if any(t["single_word"] or t["lstrip"] or t["rstrip"] or t["normalized"] or not t["content"] for t in added):
        return None
    if (
        model.get("type") != "BPE"
        or model.get("dropout") is not None
        or model.get("unk_token") is not None
        or any(map(model.get, ("continuing_subword_prefix", "end_of_word_suffix", "byte_fallback")))
        or normalizer not in (None, {"type": "NFC"})
    ):
        return None
    pre = spec.get("pre_tokenizer") or {}
    if pre.get("type") != "Sequence" or len(pre.get("pretokenizers", ())) != 2:
        return None
    split, byte_level = pre["pretokenizers"]
    if (
        split.get("type") != "Split"
        or split.get("behavior") != "Isolated"
        or split.get("invert")
        or byte_level.get("type") != "ByteLevel"
        or byte_level.get("use_regex")
        or byte_level.get("add_prefix_space")
    ):
        return None
    post = spec.get("post_processor")
    if post is not None and post.get("type") not in ("ByteLevel", "TemplateProcessing"):
        return None
    grammar = GRAMMARS.get((split.get("pattern") or {}).get("Regex"))
    return None if grammar is None else (grammar, normalizer is not None)


def _byte_alphabet() -> list[str]:
    printable = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    shifted = iter(range(256, 512))
    return [chr(b if b in printable else next(shifted)) for b in range(256)]


def _merge_table(vocab: dict, merges: list) -> np.ndarray:
    """Rank ordered (left, right, joined) ids, looked up in bulk."""
    if not merges:
        return np.zeros((0, 3), dtype=np.int32)
    pairs = [m.split(" ", 1) for m in merges] if isinstance(merges[0], str) else merges
    lefts, rights = zip(*pairs, strict=True)
    joined = list(map(str.__add__, lefts, rights))
    ids = [operator.itemgetter(*side)(vocab) for side in (lefts, rights, joined)]
    return np.array(ids, dtype=np.int32).reshape(3, -1).T.copy()


def _word_table(vocab: dict, alphabet: list[str]) -> tuple[bytes, np.ndarray, np.ndarray]:
    """The byte spelling of every vocabulary entry spelled only in the ByteLevel alphabet, converted in one pass."""
    tokens = [token for token in vocab if token]
    points = np.frombuffer("".join(tokens).encode("utf-32-le"), dtype=np.uint32)
    to_byte = np.full(512, -1, dtype=np.int32)
    to_byte[[ord(ch) for ch in alphabet]] = np.arange(256)
    values = np.where(points < 512, to_byte[np.minimum(points, 511)], -1)
    lengths = np.fromiter(map(len, tokens), dtype=np.int64, count=len(tokens))
    starts = np.concatenate(([0], np.cumsum(lengths)[:-1]))
    keep = np.add.reduceat(values < 0, starts) == 0
    spelled = values[np.repeat(keep, lengths)].astype(np.uint8).tobytes()
    offsets = np.concatenate(([0], np.cumsum(lengths[keep]))).astype(np.uint32)
    ids = np.array(operator.itemgetter(*tokens)(vocab), dtype=np.int32).reshape(-1)[keep]
    return spelled, offsets, ids


def _added_tables(tokens) -> tuple:
    """Added tokens for a leftmost longest match: spellings bucketed by their first two bytes, longest first."""
    spelled = [(t["content"].encode(), t["id"]) for t in tokens]
    text = b"".join(s for s, _ in spelled)
    offsets = np.concatenate(([0], np.cumsum([len(s) for s, _ in spelled]))).astype(np.uint32)
    ids = np.array([i for _, i in spelled], dtype=np.int32)
    long = sorted((s[0] << 8 | s[1], -len(s), k) for k, (s, _) in enumerate(spelled) if len(s) >= 2)
    order = np.zeros(len(spelled), dtype=np.uint32)  # entries past the long tokens are never read
    order[: len(long)] = [k for _, _, k in long]
    keys = np.array([key for key, _, _ in long], dtype=np.int64)
    buckets = np.searchsorted(keys, np.arange(ADDED_BUCKETS), side="left").astype(np.uint32)
    single = np.full(256, -1, dtype=np.int32)
    for s, i in spelled:
        if len(s) == 1:
            single[s[0]] = i
    return text, offsets, ids, buckets, order, single


def _tables(spec: dict) -> dict | None:
    settings = grammar(spec)
    if settings is None:
        return None
    (style, contractions, digits), nfc = settings
    model, added = spec["model"], spec.get("added_tokens", ())
    vocab = model["vocab"]
    if max([*vocab.values(), *(t["id"] for t in added)], default=0) > np.iinfo(np.int32).max:
        return None
    alphabet = _byte_alphabet()
    byte_ids = np.array([vocab[ch] for ch in alphabet], dtype=np.int32)
    has_words = bool(model.get("ignore_merges"))
    words, word_offsets, word_ids = b"", np.zeros(1, np.uint32), np.zeros(0, np.int32)
    if has_words:
        words, word_offsets, word_ids = _word_table(vocab, alphabet)
    added_text, added_offsets, added_ids, buckets, order, single = _added_tables(added)
    return {
        "settings": np.array([style, contractions, digits, nfc, has_words], dtype=np.int32),
        "byte_ids": byte_ids,
        "merges": _merge_table(vocab, model["merges"]),
        "words": np.frombuffer(words, dtype=np.uint8),
        "word_offsets": word_offsets,
        "word_ids": word_ids,
        "added_text": np.frombuffer(added_text, dtype=np.uint8),
        "added_offsets": added_offsets,
        "added_ids": added_ids,
        "buckets": buckets,
        "order": order,
        "single": single,
    }


# The tables native_bpe_open reads, in its order, then its counts.
TABLES = ("byte_ids", "merges", "words", "word_offsets", "word_ids", "added_text", "added_offsets", "added_ids")
TABLES += ("buckets", "order", "single")
COUNTS = ("merges", "word_ids", "added_ids")  # the table lengths, then the split settings
_TABLES_FORMAT = "native_bpe tables 2\n"  # names the layout below in the saved file's hash


def _checked(tables: dict) -> dict:
    """``tables`` when every array has the size the C side reads, else ValueError."""
    t, words, added = tables, len(tables["word_ids"]), len(tables["added_ids"])
    sizes = {"settings": 5, "byte_ids": 256, "word_offsets": words + 1, "added_offsets": added + 1, "order": added}
    wrong = [name for name, size in {**sizes, "buckets": ADDED_BUCKETS, "single": 256}.items() if t[name].size != size]
    if t["merges"].ndim != 2 or t["merges"].shape[1] != 3:
        wrong.append("merges")
    if int(t["word_offsets"][-1]) != t["words"].size or int(t["added_offsets"][-1]) != t["added_text"].size:
        wrong.append("spellings")
    if wrong:
        raise ValueError(f"native BPE tables of the wrong size: {', '.join(wrong)}")
    return tables


def saved_tables(backend: Tokenizer, library: Path, serialized: str | None = None) -> dict | None:
    """Caches tables and unsupported configurations by layout and serialized tokenizer."""
    text = backend.to_str() if serialized is None else serialized
    saved = library.with_name(f"tables-{hashlib.sha256((_TABLES_FORMAT + text).encode()).hexdigest()[:16]}.npz")
    if saved.exists():
        try:
            with np.load(saved) as stored:
                tables = {name: stored[name] for name in stored.files}
            return _checked(tables) if tables else None
        except Exception as error:  # a damaged file costs one build, never the run
            sys.stderr.write(f"WARNING native_bpe rebuilds the damaged table {saved.name}: {error!r}\n")
    tables = _tables(json.loads(text))
    try:
        partial = saved.with_suffix(f".{os.getpid()}.npz")
        np.savez(partial, **(_checked(tables) if tables else {}))
        partial.replace(saved)
    except OSError:
        pass  # a read only scratch only costs the next launch this build
    return tables
