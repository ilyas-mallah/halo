"""The flat arrays the native encoder is opened from, built from a SentencePiece BPE tokenizer.json (Gemma), and
their copy saved beside the library."""

import contextlib
import hashlib
import json
import operator
import sys
import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from halo.data.pipeline.native_bpe_json import ParsedMerges, ParsedVocab

ADDED_BUCKETS = 65537  # one offset per first two bytes, and the end


def _splits_a_merge(merges: Sequence) -> bool:
    """A merge joining a symbol to a marker led token crosses a split the scanner inserts, but the "> </" one."""
    mark = "\u2581"
    return any(
        right.startswith(mark)
        and not left.endswith(mark)
        and not (left.endswith(">") and right.startswith(mark + "</"))
        for left, right in _pairs(merges)
    )


def covered(spec: dict) -> bool:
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


def _pairs(merges: Sequence) -> Sequence:
    return [m.split(" ", 1) for m in merges] if merges and isinstance(merges[0], str) else merges


def _merge_table(vocab: Mapping, merges: Sequence) -> np.ndarray:
    """Rank ordered (left, right, joined) ids, looked up in bulk."""
    if isinstance(merges, ParsedMerges):
        return merges.vocab.triples.copy()
    if not merges:
        return np.zeros((0, 3), dtype=np.int32)
    lefts, rights = zip(*_pairs(merges), strict=True)
    joined = list(map(str.__add__, lefts, rights))
    ids = [operator.itemgetter(*side)(vocab) for side in (lefts, rights, joined)]
    return np.array(ids, dtype=np.int32).reshape(3, -1).T.copy()


def _chars_table(vocab: Mapping) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
    if not covered(spec):
        return None
    model, added, vocab = spec["model"], spec.get("added_tokens", ()), spec["model"]["vocab"]
    ids = vocab.ids.tolist() if isinstance(vocab, ParsedVocab) else vocab.values()
    if max([*ids, *(t["id"] for t in added)], default=0) > np.iinfo(np.int32).max:
        return None
    arrays = (
        np.array([vocab[f"<0x{c:02X}>"] for c in range(256)], dtype=np.int32),
        _merge_table(vocab, model["merges"]),
        *_chars_table(vocab),
        *_added_tables(added),
    )
    return dict(zip(TABLES, arrays, strict=True))


# The tables native_bpe_open reads, in its order, then its counts.
TABLES = "byte_ids merges words word_offsets word_ids added_text added_offsets added_ids buckets single".split()  # noqa: SIM905
COUNTS = ("merges", "word_ids", "added_ids")  # the table lengths
_TABLES_FORMAT = "native_bpe tables 7 sentencepiece\n"  # names the layout below in the saved file's hash


def _checked(tables: dict) -> dict:
    """``tables`` when every array has the size the C side reads, else ValueError."""
    t, words, added = tables, len(tables["word_ids"]), len(tables["added_ids"])
    sizes = {"byte_ids": 256, "word_offsets": words + 1, "added_offsets": added + 1}
    wrong = [name for name, size in {**sizes, "buckets": ADDED_BUCKETS, "single": 256}.items() if t[name].size != size]
    if t["merges"].ndim != 2 or t["merges"].shape[1] != 3:
        wrong.append("merges")
    if int(t["word_offsets"][-1]) != t["words"].size or int(t["added_offsets"][-1]) != t["added_text"].size:
        wrong.append("spellings")
    if wrong:
        raise ValueError(f"native BPE tables of the wrong size: {', '.join(wrong)}")
    return tables


def read_tables(text: str | bytes, read: Callable[[str | bytes], dict | None] | None = None) -> dict | None:
    """The tables of a tokenizer.json text, None for a configuration the encoder skips. ``read`` parses the text
    faster than json.loads when it can, and returns None when it cannot."""
    return _tables((read and read(text)) or json.loads(text))


def _table_digest(name: str, tables: dict) -> bytes:
    digest = hashlib.sha256(name.encode())
    for key, array in sorted(tables.items()):
        digest.update(repr((key, array.dtype.str, array.shape)).encode())
        digest.update(memoryview(array.reshape(-1)).cast("B"))
    return digest.digest()


def load_tables(saved: Path) -> dict | None:
    """Tables :func:`save_tables` wrote, {} for a configuration it saved as skipped, None when the file is missing
    or damaged."""
    try:
        with np.load(saved) as stored:
            tables = {name: stored[name] for name in stored.files if name != "digest"}
            if stored["digest"].tobytes() != _table_digest(saved.name, tables):
                raise ValueError("the table data does not match its saved digest")
        return _checked(tables) if tables else {}
    except FileNotFoundError:
        return None
    except Exception as error:  # a damaged file costs one build, never the run
        sys.stderr.write(f"WARNING native_bpe rebuilds the damaged table {saved.name}: {error!r}\n")
        return None


def save_tables(tables: dict | None, saved: Path) -> None:
    """Writes ``tables`` (None: a skipped configuration) whole or not at all; a read only scratch writes nothing."""
    partial = saved.with_suffix(f".{uuid.uuid4().hex}.npz")
    arrays = _checked(tables) if tables else {}
    digest = np.frombuffer(_table_digest(saved.name, arrays), dtype=np.uint8)
    try:
        np.savez(partial, digest=digest, **arrays)
        partial.replace(saved)
    except OSError:
        with contextlib.suppress(OSError):
            partial.unlink(missing_ok=True)


def saved_tables(
    backend: Tokenizer,
    library: Path,
    serialized: str | None = None,
    read: Callable[[str | bytes], dict | None] | None = None,
) -> dict | None:
    """Caches tables and unsupported configurations by layout and serialized tokenizer (:func:`read_tables`)."""
    text = backend.to_str() if serialized is None else serialized
    saved = library.with_name(f"tables-{hashlib.sha256((_TABLES_FORMAT + text).encode()).hexdigest()[:16]}.npz")
    if (tables := load_tables(saved)) is not None:
        return tables or None
    tables = read_tables(text, read)
    save_tables(tables, saved)
    return tables
