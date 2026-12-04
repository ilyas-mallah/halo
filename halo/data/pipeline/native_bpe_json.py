"""A tokenizer.json's model vocab and merges read by native_bpe.c into flat arrays, behind a mapping and a sequence the
table builders read as they read json.loads output; every other part of the text goes through json.loads."""

import ctypes
import itertools
import json
import weakref
from collections.abc import Iterator, Mapping, Sequence

import numpy as np


class _Parsed(ctypes.Structure):
    _fields_ = [
        ("tokens", ctypes.c_void_p),
        ("offsets", ctypes.c_void_p),
        ("ids", ctypes.c_void_p),
        ("count", ctypes.c_int64),
        ("merges", ctypes.c_void_p),
        ("merge_count", ctypes.c_int64),
        ("vocab_span", ctypes.c_int64 * 2),
        ("merges_span", ctypes.c_int64 * 2),
        ("slots", ctypes.c_void_p),
        ("slot_mask", ctypes.c_size_t),
    ]


def configure_reader(lib: ctypes.CDLL) -> None:
    """Declares the reader's entry points on a loaded native_bpe library."""
    p, n = ctypes.c_void_p, ctypes.c_size_t
    lib.native_bpe_parse.restype, lib.native_bpe_parse.argtypes = ctypes.POINTER(_Parsed), [p, n]
    lib.native_bpe_parsed_free.restype, lib.native_bpe_parsed_free.argtypes = None, [ctypes.POINTER(_Parsed)]
    lib.native_bpe_parsed_id.restype = ctypes.c_int32
    lib.native_bpe_parsed_id.argtypes = [ctypes.POINTER(_Parsed), ctypes.c_char_p, n]


def _array(address: int | None, dtype, count: int) -> np.ndarray:
    if not count:
        return np.zeros(0, dtype)
    return np.ctypeslib.as_array(
        ctypes.cast(address, ctypes.POINTER(np.ctypeslib.as_ctypes_type(dtype))), (count,)
    ).copy()


class ParsedVocab(Mapping):
    """Spelling to id, in text order. ``spellings``, ``offsets`` and ``ids`` hold it flat, as UTF-8."""

    def __init__(self, lib: ctypes.CDLL, handle):
        parsed = handle.contents
        self._lib, self._handle = lib, handle
        self.offsets = _array(parsed.offsets, np.int64, parsed.count + 1)
        self.spellings = _array(parsed.tokens, np.uint8, int(self.offsets[-1]))
        self.ids = _array(parsed.ids, np.int32, parsed.count)
        self.triples = _array(parsed.merges, np.int32, 3 * parsed.merge_count).reshape(-1, 3)
        weakref.finalize(self, lib.native_bpe_parsed_free, handle)

    def __getitem__(self, token: str) -> int:
        spelled = token.encode() if isinstance(token, str) else None
        found = -1 if spelled is None else self._lib.native_bpe_parsed_id(self._handle, spelled, len(spelled))
        if found < 0:
            raise KeyError(token)
        return int(found)

    def __iter__(self) -> Iterator[str]:
        data, offsets = self.spellings.tobytes(), self.offsets.tolist()
        return (data[a:b].decode() for a, b in itertools.pairwise(offsets))

    def __len__(self) -> int:
        return len(self.ids)


class ParsedMerges(Sequence):
    """The merges in rank order as (left, right) spellings; ``vocab.triples`` holds them as (left, right, joined) ids."""

    def __init__(self, vocab: ParsedVocab):
        self.vocab = vocab
        self._spelled: list[str] | None = None

    def __getitem__(self, index):
        if self._spelled is None:
            spelled = list(self.vocab)
            by_id = dict(zip(self.vocab.ids.tolist(), spelled, strict=True))
            self._spelled = [by_id[i] for i in range(max(by_id, default=-1) + 1)] if by_id else []
            self._by_id = by_id
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        left, right, _ = self.vocab.triples[index].tolist()
        return self._by_id[left], self._by_id[right]

    def __len__(self) -> int:
        return len(self.vocab.triples)


def read_spec(text: str | bytes, lib: ctypes.CDLL) -> dict | None:
    """``json.loads(text)`` with the model's vocab and merges read in C, or None when the reader refuses the text."""
    data = text.encode() if isinstance(text, str) else text
    handle = lib.native_bpe_parse(data, len(data))
    if not handle:
        return None
    parsed = handle.contents
    vocab = ParsedVocab(lib, handle)
    spans = sorted([(*parsed.vocab_span, b"{}"), (*parsed.merges_span, b"[]")])
    pieces, at = [], 0
    for start, end, empty in spans:
        pieces += [data[at:start], empty]
        at = end
    spec = json.loads(b"".join([*pieces, data[at:]]))
    spec["model"]["vocab"], spec["model"]["merges"] = vocab, ParsedMerges(vocab)
    return spec
