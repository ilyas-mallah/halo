"""The flat arrays the native encoder is opened from, built from a tokenizer.json of a split grammar it covers,
and their copy saved beside the library."""

import contextlib
import hashlib
import json
import operator
import os
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

# The split grammars the scanner implements, keyed by the exact pattern: (style, contractions, longest digit run).
CASED_WORDS, LETTER_RUNS, SENTENCEPIECE = 0, 1, 2  # the styles of native_bpe.c
ADDED_BUCKETS = 65537  # one offset per first two bytes, and the end
UPPERS = r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]"
LOWERS = r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]"
_LEAD = r"[^\r\n\p{L}\p{N}]?"
_CONTRACTION = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
_TAIL = r" ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"  # LETTER_RUNS drops the slash
_WORDS = f"{_LEAD}{UPPERS}*{LOWERS}+%s|{_LEAD}{UPPERS}+{LOWERS}*%s|%s|{_TAIL}"  # suffix, suffix, digits
GRAMMARS = {
    _WORDS % (_CONTRACTION, _CONTRACTION, r"\p{N}{1,3}"): (CASED_WORDS, 1, 3),
    _WORDS % ("", "", r"\p{N}"): (CASED_WORDS, 0, 1),
    rf"{_CONTRACTION[:-1]}|{_LEAD}\p{{L}}+|\p{{N}}|{_TAIL.replace('/', '')}": (LETTER_RUNS, 1, 1),
    rf"{_CONTRACTION[:-1]}|{_LEAD}\p{{L}}+|\p{{N}}{{1,3}}|{_TAIL.replace('/', '')}": (LETTER_RUNS, 1, 3),
}


def _splits_a_merge(merges: list) -> bool:
    """A merge joining a symbol to a marker led token crosses a split the scanner inserts, but the "> </" one."""
    mark = "\u2581"
    return any(
        right.startswith(mark)
        and not left.endswith(mark)
        and not (left.endswith(">") and right.startswith(mark + "</"))
        for left, right in _pairs(merges)
    )


def _sentencepiece(spec: dict) -> bool:
    """The SentencePiece BPE signature: a Replace space normalizer, a bare Split pre tokenizer, byte fallback."""
    model, pre, normalizer, post = (
        spec.get("model") or {},
        spec.get("pre_tokenizer") or {},
        spec.get("normalizer"),
        spec.get("post_processor"),
    )
    single = [p["Sequence"]["id"] for p in (post or {}).get("single", ()) if "Sequence" in p]
    added = spec.get("added_tokens", ())
    return (
        not any(t["single_word"] or t["lstrip"] or t["rstrip"] or t["normalized"] or not t["content"] for t in added)
        and model.get("type") == "BPE"
        and model.get("dropout") is None
        and model.get("unk_token") is not None
        and model.get("fuse_unk") is True
        and model.get("byte_fallback") is True
        and not model.get("ignore_merges")
        and not any(map(model.get, ("continuing_subword_prefix", "end_of_word_suffix")))
        and (normalizer or {}).get("type") == "Replace"
        and (normalizer or {}).get("pattern") == {"String": " "}
        and (normalizer or {}).get("content") == "\u2581"
        and pre.get("type") == "Split"
        and (pre.get("pattern") or {}) == {"String": " "}
        and pre.get("behavior") == "MergedWithPrevious"
        and not pre.get("invert")
        and single == ["A"]
        and "\u2581" in model["vocab"]
        and not _splits_a_merge(model["merges"])
    )


def grammar(spec: dict) -> tuple[tuple[int, int, int], bool] | None:
    """Returns the exact scanner settings and NFC flag for supported tokenizers."""
    model, pre = spec.get("model") or {}, spec.get("pre_tokenizer") or {}
    added, normalizer = spec.get("added_tokens", ()), spec.get("normalizer")
    post: dict = spec.get("post_processor") or {"type": "ByteLevel"}
    processors: list[dict] = post["processors"] if post["type"] == "Sequence" else [post]
    if _sentencepiece(spec):
        return (SENTENCEPIECE, 0, 0), False
    split, byte_level = pre["pretokenizers"] if len(pre.get("pretokenizers", ())) == 2 else ({}, {})
    refused = (
        any(t["single_word"] or t["lstrip"] or t["rstrip"] or t["normalized"] or not t["content"] for t in added)
        or model.get("type") != "BPE"
        or model.get("dropout") is not None
        or model.get("unk_token") is not None
        or any(map(model.get, ("continuing_subword_prefix", "end_of_word_suffix", "byte_fallback")))
        or normalizer not in (None, {"type": "NFC"})
        or pre.get("type") != "Sequence"
        or split.get("type") != "Split"
        or (split.get("behavior"), split.get("invert", False)) not in (("Isolated", False), ("Removed", True))
        or byte_level.get("type") != "ByteLevel"
        or byte_level.get("use_regex")
        or byte_level.get("add_prefix_space")
        or any(
            p["type"] != "ByteLevel"
            and (
                p["type"] != "TemplateProcessing"
                or [t["Sequence"]["id"] for t in p["single"] if "Sequence" in t] != ["A"]
            )
            for p in processors
        )
    )
    grammar = None if refused else GRAMMARS.get((split.get("pattern") or {}).get("Regex", ""))
    return None if grammar is None else (grammar, normalizer is not None)


def _byte_alphabet() -> list[str]:
    printable = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    shifted = iter(range(256, 512))
    return [chr(b if b in printable else next(shifted)) for b in range(256)]


def _pairs(merges: list) -> list:
    return [m.split(" ", 1) for m in merges] if merges and isinstance(merges[0], str) else merges


def _merge_table(vocab: dict, merges: list) -> np.ndarray:
    """Rank ordered (left, right, joined) ids, looked up in bulk."""
    if not merges:
        return np.zeros((0, 3), dtype=np.int32)
    lefts, rights = zip(*_pairs(merges), strict=True)
    joined = list(map(str.__add__, lefts, rights))
    ids = [operator.itemgetter(*side)(vocab) for side in (lefts, rights, joined)]
    return np.array(ids, dtype=np.int32).reshape(3, -1).T.copy()


def _word_table(vocab: dict, alphabet: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The byte spelling of every vocabulary entry spelled only in the ByteLevel alphabet, converted in one pass."""
    tokens = [token for token in vocab if token]
    points = np.frombuffer("".join(tokens).encode("utf-32-le"), dtype=np.uint32)
    to_byte = np.full(512, -1, dtype=np.int32)
    to_byte[[ord(ch) for ch in alphabet]] = np.arange(256)
    values = np.where(points < 512, to_byte[np.minimum(points, 511)], -1)
    lengths = np.fromiter(map(len, tokens), dtype=np.int64, count=len(tokens))
    starts = np.concatenate(([0], np.cumsum(lengths)[:-1]))
    keep = np.add.reduceat(values < 0, starts) == 0
    spelled = values[np.repeat(keep, lengths)].astype(np.uint8)
    offsets = np.concatenate(([0], np.cumsum(lengths[keep]))).astype(np.uint32)
    ids = np.array(operator.itemgetter(*tokens)(vocab), dtype=np.int32).reshape(-1)[keep]
    return spelled, offsets, ids


def _chars_table(vocab: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One id per single character vocabulary entry, keyed by its UTF-8 spelling, for the SentencePiece symbol scan."""
    tokens = [token for token in vocab if len(token) == 1]
    encoded = [token.encode("utf-8") for token in tokens]
    spelled = b"".join(encoded)
    byte_lengths = np.fromiter(map(len, encoded), dtype=np.int64, count=len(tokens))
    offsets = np.concatenate(([0], np.cumsum(byte_lengths))).astype(np.uint32)
    ids = (
        np.array(operator.itemgetter(*tokens)(vocab), dtype=np.int32).reshape(-1) if tokens else np.zeros(0, np.int32)
    )
    return np.frombuffer(spelled, dtype=np.uint8), offsets, ids


def _added_tables(tokens) -> tuple:
    """Added tokens for a leftmost longest match: spellings bucketed by their first two bytes, longest first."""
    spelled = [(t["content"].encode(), t["id"]) for t in tokens]
    long = sorted((s[0] << 8 | s[1], -len(s), k) for k, (s, _) in enumerate(spelled) if len(s) >= 2)
    singles = [(s, i) for s, i in spelled if len(s) == 1]
    ordered = [spelled[k] for _, _, k in long] + singles
    text = b"".join(s for s, _ in ordered)
    offsets = np.concatenate(([0], np.cumsum([len(s) for s, _ in ordered]))).astype(np.uint32)
    ids = np.array([i for _, i in ordered], dtype=np.int32)
    keys = np.array([key for key, _, _ in long], dtype=np.int64)
    buckets = np.searchsorted(keys, np.arange(ADDED_BUCKETS), side="left").astype(np.uint32)
    single = np.full(256, -1, dtype=np.int32)
    single[[s[0] for s, _ in singles]] = [i for _, i in singles]
    return np.frombuffer(text, dtype=np.uint8), offsets, ids, buckets, single


def _tables(spec: dict) -> dict | None:
    if (settings := grammar(spec)) is None:
        return None
    (style, contractions, digits), nfc = settings
    model, added, vocab = spec["model"], spec.get("added_tokens", ()), spec["model"]["vocab"]
    if max([*vocab.values(), *(t["id"] for t in added)], default=0) > np.iinfo(np.int32).max:
        return None
    no_words = (np.zeros(0, np.uint8), np.zeros(1, np.uint32), np.zeros(0, np.int32))
    if style == SENTENCEPIECE:
        byte_ids, chars = np.array([vocab[f"<0x{c:02X}>"] for c in range(256)], dtype=np.int32), _chars_table(vocab)
    else:
        alphabet = _byte_alphabet()
        byte_ids = np.array([vocab[ch] for ch in alphabet], dtype=np.int32)
        chars = _word_table(vocab, alphabet) if model.get("ignore_merges") else no_words
    arrays = (
        np.array([style, contractions, digits, nfc], dtype=np.int32),
        byte_ids,
        _merge_table(vocab, model["merges"]),
        *chars,
        *_added_tables(added),
    )
    return dict(zip(("settings", *TABLES), arrays, strict=True))


# The tables native_bpe_open reads, in its order, then its counts.
TABLES = "byte_ids merges words word_offsets word_ids added_text added_offsets added_ids buckets single".split()  # noqa: SIM905
COUNTS = ("merges", "word_ids", "added_ids")  # the table lengths, then the split settings
_TABLES_FORMAT = "native_bpe tables 5\n"  # names the layout below in the saved file's hash


def _checked(tables: dict) -> dict:
    """``tables`` when every array has the size the C side reads, else ValueError."""
    t, words, added = tables, len(tables["word_ids"]), len(tables["added_ids"])
    sizes = {"settings": 4, "byte_ids": 256, "word_offsets": words + 1, "added_offsets": added + 1}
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
    with contextlib.suppress(OSError):  # a read only scratch only costs the next launch this build
        partial = saved.with_suffix(f".{os.getpid()}.npz")
        np.savez(partial, **(_checked(tables) if tables else {}))
        partial.replace(saved)
    return tables
