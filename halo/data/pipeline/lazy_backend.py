"""A tokenizer backend built from the header of a ``tokenizer.json``, with the vocabulary and merges loaded only when
something asks for them.

The Rust parse of a 17 MB Mistral file holds the GIL for 0.2 to 0.35 s, and the native encoder reads the same file
into its own tables in the build ahead. :class:`LazyBackend` stands where ``tokenizers.Tokenizer`` stands in a
``PreTrainedTokenizerFast``, and answers from a tokenizer that holds the file's header (normalizer, pre-tokenizer,
post-processor, decoder, added tokens, the model's settings) and an empty model, which loads in milliseconds. Whatever
reads the vocabulary or merges, or encodes, loads the whole tokenizer once from the header as it is by then with the
file's own vocabulary and merges put back, so every answer equals the one the full tokenizer gives.

The layout the scanner takes is the one ``Tokenizer.save(pretty=True)`` writes, one vocabulary entry a line; any
other file is not read lazily."""

import copy
import hashlib
import json
import os
import re
from pathlib import Path

from tokenizers import Tokenizer

# What the scanner needs of a pretty printed file. A newline never sits inside a JSON string, so each of these is
# structure and not the text of a token.
_MODEL = b'\n  "model": {\n'
_VOCAB = b'\n    "vocab": '
_MERGES = b'\n    },\n    "merges": '
_ENTRY = b'\n      "'
_END = b"\n    ]\n  }\n}"

# The header's own names. Added tokens come first when a token is looked up, so what the header answers for one of
# them is what the full tokenizer answers, and everything else is asked of the full tokenizer.
_HEADER = frozenset(
    {
        "decoder",
        "enable_padding",
        "enable_truncation",
        "encode_special_tokens",
                "no_padding",
        "no_truncation",
        "normalizer",
        "num_special_tokens_to_add",
        "padding",
        "post_processor",
        "pre_tokenizer",
        "truncation",
    }
)
_OWN = ("_header", "_split", "_full", "_base", "_ids", "_spelled", "_held")
_DIGITS = re.compile(rb"\d+")
_SETTERS = frozenset({"decoder", "encode_special_tokens", "normalizer", "post_processor", "pre_tokenizer"})


class Split:
    """Where a pretty printed ``tokenizer.json``'s vocabulary and merges are: byte ranges of ``data``."""

    def __init__(self, data: bytes, vocab: tuple[int, int], merges: tuple[int, int], entries: int):
        self.data, self.vocab, self.merges, self.entries = data, vocab, merges, entries

    def header(self) -> str:
        """The file with an empty vocabulary and no merges."""
        (vocab_start, vocab_end), (merges_start, merges_end) = self.vocab, self.merges
        data = self.data
        return b"".join((data[:vocab_start], b"{}", data[vocab_end:merges_start], b"[]", data[merges_end:])).decode()


def split_file(data: bytes) -> Split | None:
    """The vocabulary and merges ranges of a file in the layout above, None for any other."""
    model = data.rfind(_MODEL)
    vocab_key = data.find(_VOCAB, model) if model >= 0 else -1
    merges_key = data.find(_MERGES, vocab_key) if vocab_key >= 0 else -1
    if merges_key < 0 or data.count(b'"vocab"', model) != 1 or data.count(b'"merges"', merges_key) != 1:
        return None
    end = len(data)
    while end and data[end - 1] == 10:  # newlines after the file's last brace
        end -= 1
    vocab_start, merges_start = vocab_key + len(_VOCAB), merges_key + len(_MERGES)
    if data[end - len(_END) : end] != _END or not data.startswith(b"{" + _ENTRY, vocab_start):
        return None
    if not data.startswith(b"[\n", merges_start):
        return None
    vocab_end = merges_key + len(b"\n    }")
    merges_end = end - len(b"\n  }\n}")
    entries = data.count(_ENTRY, vocab_start, vocab_end)
    return Split(data, (vocab_start, vocab_end), (merges_start, merges_end), entries)


class LazyBackend:
    """``tokenizers.Tokenizer`` by name for the calls above, the full one for every other. Held by a
    ``PreTrainedTokenizerFast`` as its ``_tokenizer``."""

    def __init__(self, header: Tokenizer, split: Split, ids: dict[str, int], held: int, base: str | None = None):
        """``ids`` are the file's added tokens' ids by spelling, ``held`` how many of them the vocabulary holds."""
        object.__setattr__(self, "_header", header)
        object.__setattr__(self, "_split", split)
        object.__setattr__(self, "_full", None)
        object.__setattr__(self, "_base", header.to_str() if base is None else base)
        object.__setattr__(self, "_ids", ids)
        object.__setattr__(self, "_spelled", {i: token for token, i in ids.items()})
        object.__setattr__(self, "_held", held)

    @property
    def loaded(self) -> bool:
        return self._full is not None

    def header_text(self) -> str:
        """The header's serialization now; ``unchanged`` says whether anything has edited it since the file."""
        return self._header.to_str()

    @property
    def unchanged(self) -> bool:
        """True while nothing has edited the header: the full tokenizer is the file's own."""
        return self._full is None and self._header.to_str() == self._base

    def digest(self) -> str:
        """A hash of the file's text that the header does not hold, for a cache key."""
        data, (a, b), (c, d) = self._split.data, self._split.vocab, self._split.merges
        digest = hashlib.sha256()
        for start, end in ((a, b), (c, d)):
            digest.update(memoryview(data)[start:end])
        return digest.hexdigest()

    def load(self) -> Tokenizer:
        """The full tokenizer: the header as it is now with the file's vocabulary and merges put in."""
        if self._full is None:
            text = self._header.to_str()
            vocab, merges = text.rfind('"vocab":{}'), text.rfind('"merges":[]')
            if vocab < 0 or merges < vocab or text.count('"vocab":{}') != 1 or text.count('"merges":[]') != 1:
                raise ValueError("the header's model does not end in its empty vocabulary and merges")
            data, (a, b), (c, d) = self._split.data, self._split.vocab, self._split.merges
            full = "".join(
                (
                    text[: vocab + len('"vocab":')],
                    data[a:b].decode(),
                    text[vocab + len('"vocab":{}') : merges + len('"merges":')],
                    data[c:d].decode(),
                    text[merges + len('"merges":[]') :],
                )
            )
            object.__setattr__(self, "_full", Tokenizer.from_str(full))
        return self._full

    def _target(self):
        return self._full if self._full is not None else self._header

    def __getattr__(self, name):
        if name.startswith("__") or name in _OWN:  # not built yet, or a protocol
            raise AttributeError(name)
        if name in _HEADER:
            return getattr(self._target(), name)
        return getattr(self.load(), name)

    def __setattr__(self, name, value):
        if name in _SETTERS:
            setattr(self._target(), name, value)
        else:
            setattr(self.load(), name, value)

    def get_vocab_size(self, with_added_tokens: bool = True) -> int:
        """The vocabulary's entries, and the added tokens it does not hold when asked for them."""
        if self._full is not None:
            return self._full.get_vocab_size(with_added_tokens)
        return self._split.entries + (len(self._ids) - self._held if with_added_tokens else 0)

    def get_added_tokens_decoder(self) -> dict:
        """The added tokens by id. The header, with no vocabulary, numbers them from zero; the ids a full tokenizer
        gives them are the file's (:func:`lazy_backend` reads the file only when they are)."""
        if self._full is not None:
            return self._full.get_added_tokens_decoder()
        return {self._ids[token.content]: token for token in self._header.get_added_tokens_decoder().values()}

    def token_to_id(self, token: str):
        if self._full is not None:
            return self._full.token_to_id(token)
        found = self._ids.get(token)
        return found if found is not None else self.load().token_to_id(token)

    def id_to_token(self, id: int):
        if self._full is not None:
            return self._full.id_to_token(id)
        found = self._spelled.get(id)
        return found if found is not None else self.load().id_to_token(id)

    def add_tokens(self, tokens: list) -> int:
        return self._add("add_tokens", tokens)

    def add_special_tokens(self, tokens: list) -> int:
        return self._add("add_special_tokens", tokens)

    def _add(self, name: str, tokens: list) -> int:
        """Tokens all added already keep their ids wherever the vocabulary is, any other asks the full tokenizer."""
        if self._full is None and all(str(token) in self._ids for token in tokens):
            return getattr(self._header, name)(tokens)
        return getattr(self.load(), name)(tokens)

    def to_str(self, pretty: bool = False) -> str:
        return self.load().to_str(pretty)

    def __reduce__(self):
        return _from_text, (self.load().to_str(),)

    def __deepcopy__(self, memo):
        if self._full is not None:
            return copy.deepcopy(self._full, memo)
        return LazyBackend(copy.deepcopy(self._header, memo), self._split, dict(self._ids), self._held, self._base)

    def __repr__(self) -> str:
        return repr(self.load())


def _from_text(text: str) -> Tokenizer:
    return Tokenizer.from_str(text)


def _held_tokens(split: Split, added: list[dict]) -> int | None:
    """How many of the file's added tokens its vocabulary holds, None unless a full tokenizer numbers them as the file
    does. It numbers one the vocabulary holds by its entry and every other one after the last entry, in the file's
    order, so a file that numbers them otherwise (or whose spelling is escaped, which the search cannot match) is not
    read lazily."""
    data, (start, end) = split.data, split.vocab
    held, next_id = 0, split.entries
    for token in added:
        content = token["content"]
        if '"' in content or "\\" in content or any(ord(c) < 32 for c in content):
            return None
        needle = b'\n      "' + content.encode() + b'": '
        at = data.find(needle, start, end)
        if at >= 0:
            number = _DIGITS.match(data, at + len(needle))
            if number is None or int(number.group()) != token["id"]:
                return None
            held += 1
        elif token["id"] == next_id:
            next_id += 1
        else:
            return None
    return held


def lazy_backend(file: str | os.PathLike) -> LazyBackend | None:
    """A lazy backend of the tokenizer.json ``file``, None for a file the scanner does not read."""
    split = split_file(Path(file).read_bytes())
    if split is None:
        return None
    added = json.loads(split.header()).get("added_tokens") or []
    held = _held_tokens(split, added)
    ids = {token["content"]: token["id"] for token in added}
    if held is None or len(ids) != len(added):
        return None
    return LazyBackend(Tokenizer.from_str(split.header()), split, ids, held)
