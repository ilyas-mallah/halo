"""A backend read from a tokenizer.json's header answers as the full tokenizer does and loads the vocabulary only when
something asks for it."""

import copy
import json
import pickle
import re
import shutil

import pyarrow as pa
import pytest
from tokenizers import Tokenizer, processors
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from halo.data.pipeline import native_bpe
from halo.data.pipeline.lazy_backend import LazyBackend, lazy_backend, split_file
from halo.data.pipeline.text_rows import tokenize_text_arrow
from halo.data.preprocessed.prepare_dataset_tool import _tokenizer_load_kwargs
from tests.cpu.data.test_native_bpe import _O200K, _TEXTS, _tokenizer

pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs a C compiler")


@pytest.fixture(scope="module")
def stock():
    backend = _tokenizer(_O200K, True)
    backend.post_processor = processors.ByteLevel(trim_offsets=True)  # as a file with no template has
    return backend


@pytest.fixture
def file(stock, tmp_path):
    stock.save(str(tmp_path / "tokenizer.json"), pretty=True)
    return tmp_path / "tokenizer.json"


def test_the_scanner_finds_the_vocabulary_and_merges_of_a_pretty_file(stock, file):
    split = split_file(file.read_bytes())
    assert split is not None and split.entries == len(stock.get_vocab(with_added_tokens=False))
    vocab = json.loads(split.data[slice(*split.vocab)])
    merges = json.loads(split.data[slice(*split.merges)])
    spec = json.loads(stock.to_str())
    assert vocab == spec["model"]["vocab"] and merges == spec["model"]["merges"]
    header = json.loads(split.header())
    assert header["model"]["vocab"] == {} and header["model"]["merges"] == []
    assert {k: v for k, v in header.items() if k != "model"} == {k: v for k, v in spec.items() if k != "model"}


@pytest.mark.parametrize("text", ["{}", '{"model": {"vocab": {}, "merges": []}}', ""])
def test_a_file_in_another_layout_is_not_read_lazily(stock, tmp_path, text):
    assert split_file(text.encode()) is None
    (tmp_path / "tokenizer.json").write_text(stock.to_str())  # compact, one line
    assert lazy_backend(tmp_path / "tokenizer.json") is None


def test_a_vocabulary_that_names_the_keys_is_read_as_any_other(stock, tmp_path):
    spec = json.loads(stock.to_str())
    spec["model"]["vocab"]["vocab"] = max(spec["model"]["vocab"].values()) + 1
    spec["model"]["vocab"]["merges"] = max(spec["model"]["vocab"].values()) + 1
    named = Tokenizer.from_str(json.dumps(spec))
    named.save(str(tmp_path / "tokenizer.json"), pretty=True)
    lazy = lazy_backend(tmp_path / "tokenizer.json")
    assert lazy is None or lazy.to_str() == named.to_str(), "read lazily, whole again; or left to the stock load"


def test_the_header_answers_what_the_full_tokenizer_answers(stock, file):
    lazy = lazy_backend(file)
    assert isinstance(lazy, LazyBackend) and lazy.unchanged
    assert lazy.get_vocab_size() == stock.get_vocab_size()
    assert lazy.get_vocab_size(False) == stock.get_vocab_size(False)
    assert lazy.get_added_tokens_decoder() == stock.get_added_tokens_decoder()
    for part in ("normalizer", "pre_tokenizer", "post_processor", "decoder"):
        assert type(getattr(lazy, part)) is type(getattr(stock, part))
    assert lazy.padding is None and lazy.truncation is None and not lazy.encode_special_tokens
    assert lazy.num_special_tokens_to_add(False) == stock.num_special_tokens_to_add(False)
    for token, index in stock.get_vocab(with_added_tokens=True).items():
        if token in ("<s>", "</s>", "<|start|>"):
            assert lazy.token_to_id(token) == index and lazy.id_to_token(index) == token
    assert not lazy.loaded, "everything above is the header's"
    assert lazy.token_to_id("ab") == stock.token_to_id("ab") and lazy.loaded, "a vocabulary entry loads the rest"


def test_the_vocabulary_size_counts_an_added_token_the_vocabulary_holds_once(stock, tmp_path):
    held = Tokenizer.from_str(stock.to_str())
    kept = sorted(held.get_vocab(with_added_tokens=False), key=len)[300:303]
    assert held.add_tokens(kept) == len(kept)
    assert [held.token_to_id(t) for t in kept] == [stock.token_to_id(t) for t in kept], "they keep their entries' ids"
    held.save(str(tmp_path / "tokenizer.json"), pretty=True)
    lazy = lazy_backend(tmp_path / "tokenizer.json")
    assert lazy is not None
    assert lazy.get_vocab_size() == held.get_vocab_size() and lazy.get_vocab_size(False) == held.get_vocab_size(False)
    assert lazy.get_added_tokens_decoder() == held.get_added_tokens_decoder()
    assert [lazy.token_to_id(t) for t in kept] == [held.token_to_id(t) for t in kept]
    assert not lazy.loaded


def test_many_added_tokens_the_vocabulary_lacks_beside_a_few_it_holds_number_as_the_full_tokenizer_does(
    stock, tmp_path
):
    many = Tokenizer.from_str(stock.to_str())
    kept = sorted(many.get_vocab(with_added_tokens=False), key=len)[300:303]
    many.add_tokens(kept)
    many.add_special_tokens([f"<|reserved_{i}|>" for i in range(300)])
    many.save(str(tmp_path / "tokenizer.json"), pretty=True)
    lazy = lazy_backend(tmp_path / "tokenizer.json")
    assert lazy is not None and not lazy.loaded
    assert (
        lazy.get_vocab_size() == many.get_vocab_size()
        and lazy.get_added_tokens_decoder() == many.get_added_tokens_decoder()
    )


def test_added_tokens_a_full_tokenizer_would_number_otherwise_are_not_read_lazily(file):
    text = file.read_text()
    number = re.search(r'"added_tokens": \[\s*\{\s*"id": (\d+)', text)
    assert number is not None
    file.write_text(text[: number.start(1)] + str(int(number.group(1)) + 7) + text[number.end(1) :])
    assert lazy_backend(file) is None, "edited by hand: the stock load numbers them by the vocabulary, not the file"


def test_what_the_vocabulary_answers_loads_it_and_matches(stock, file):
    lazy = lazy_backend(file)
    assert lazy.to_str() == stock.to_str() and lazy.loaded
    assert lazy.get_vocab() == stock.get_vocab()
    encodings = lazy.encode_batch_fast(_TEXTS, add_special_tokens=False)
    assert [e.ids for e in encodings] == [e.ids for e in stock.encode_batch_fast(_TEXTS, add_special_tokens=False)]
    assert isinstance(lazy.model, type(stock.model)) and lazy.model.__class__.__name__ == "BPE"


def test_edits_made_before_the_load_carry_into_the_full_tokenizer(stock, file):
    lazy, full = lazy_backend(file), Tokenizer.from_str(stock.to_str())
    for backend in (lazy, full):
        backend.enable_truncation(max_length=17)
        backend.post_processor = processors.ByteLevel(trim_offsets=False)
        backend.encode_special_tokens = True
    assert not lazy.loaded and not lazy.unchanged
    assert lazy.to_str() == full.to_str()


def test_tokens_added_already_keep_their_ids_and_new_ones_take_the_full_tokenizers(stock, file):
    lazy, full = lazy_backend(file), Tokenizer.from_str(stock.to_str())
    assert lazy.add_special_tokens(["<s>", "</s>"]) == full.add_special_tokens(["<s>", "</s>"]) == 0
    assert not lazy.loaded
    assert lazy.add_tokens(["brand-new", "ab"]) == full.add_tokens(["brand-new", "ab"])
    assert lazy.loaded and lazy.to_str() == full.to_str()
    assert lazy.token_to_id("brand-new") == full.token_to_id("brand-new")


def test_a_copy_or_a_pickle_is_a_full_tokenizer_and_a_copy_of_a_header_stays_one(stock, file):
    lazy = lazy_backend(file)
    again = copy.deepcopy(lazy)
    assert isinstance(again, LazyBackend) and not again.loaded and not lazy.loaded and again.unchanged
    again.enable_truncation(max_length=5)
    assert lazy.unchanged and not again.unchanged
    assert pickle.loads(pickle.dumps(lazy)).to_str() == stock.to_str()
    assert lazy.loaded
    assert isinstance(copy.deepcopy(lazy), Tokenizer)


def _folder(stock, tmp_path):
    folder = tmp_path / "tokenizer"
    saved = PreTrainedTokenizerFast(tokenizer_object=stock, eos_token="</s>", bos_token="<s>", pad_token="<s>")
    saved.save_pretrained(folder)
    config = json.loads((folder / "tokenizer_config.json").read_text())
    config.pop("added_tokens_decoder", None)  # as the Mistral snapshot's, loaded with an empty map
    (folder / "tokenizer_config.json").write_text(json.dumps(config))
    return folder


def _load(folder, *, lazy: bool = True):
    kwargs = _tokenizer_load_kwargs(str(folder), False)
    if lazy:
        kwargs["tokenizer_object"] = native_bpe.lazy_tokenizer_object(str(folder))
    return AutoTokenizer.from_pretrained(folder, **kwargs)


def test_the_hugging_face_load_takes_the_header_and_ends_as_the_stock_load_does(stock, tmp_path):
    folder = _folder(stock, tmp_path)
    reference = _load(folder, lazy=False)
    assert native_bpe.lazy_tokenizer_object(str(folder)) is not None
    tokenizer = _load(folder)
    backend = tokenizer.backend_tokenizer
    assert isinstance(backend, LazyBackend) and not backend.loaded
    assert len(tokenizer) == len(reference) and tokenizer.eos_token_id == reference.eos_token_id
    assert tokenizer.pad_token == reference.pad_token and tokenizer.bos_token_id == reference.bos_token_id
    assert backend.unchanged and not backend.loaded, "the load edited nothing of the header"
    assert backend.to_str() == reference.backend_tokenizer.to_str(), "the record the kit hashes"
    assert tokenizer(_TEXTS)["input_ids"] == reference(_TEXTS)["input_ids"]


def test_everything_else_a_tokenizer_answers_is_the_stock_answer(stock, tmp_path):
    folder = _folder(stock, tmp_path)
    reference, tokenizer = _load(folder, lazy=False), _load(folder)
    texts = [t for t in _TEXTS if t][:8]
    for name in ("vocab_size", "all_special_ids", "all_special_tokens", "special_tokens_map", "pad_token_id"):
        assert getattr(tokenizer, name) == getattr(reference, name), name
    assert tokenizer.added_tokens_decoder == reference.added_tokens_decoder
    assert tokenizer.get_vocab() == reference.get_vocab()
    call = {"padding": True, "truncation": True, "max_length": 7}
    assert tokenizer(texts, **call) == reference(texts, **call)
    assert tokenizer(texts) == reference(texts)  # a call without them sets the same state on both
    ids = reference(texts)["input_ids"]
    assert tokenizer.batch_decode(ids) == reference.batch_decode(ids)
    assert tokenizer.convert_ids_to_tokens(ids[0]) == reference.convert_ids_to_tokens(ids[0])
    assert tokenizer.backend_tokenizer.to_str() == reference.backend_tokenizer.to_str()


def test_a_lazy_backend_is_not_read_for_a_class_that_loads_more_than_the_file(stock, tmp_path, monkeypatch):
    folder = _folder(stock, tmp_path)
    config = json.loads((folder / "tokenizer_config.json").read_text())
    config["tokenizer_class"] = "LlamaTokenizerFast"
    (folder / "tokenizer_config.json").write_text(json.dumps(config))
    assert native_bpe.lazy_tokenizer_object(str(folder)) is None
    config["tokenizer_class"] = "TokenizersBackend"
    (folder / "tokenizer_config.json").write_text(json.dumps(config))
    assert native_bpe.lazy_tokenizer_object(str(folder)) is not None
    monkeypatch.setenv("HALO_TOK_LAZY_BACKEND", "0")
    assert native_bpe.lazy_tokenizer_object(str(folder)) is None
    monkeypatch.delenv("HALO_TOK_LAZY_BACKEND")
    assert native_bpe.lazy_tokenizer_object(str(folder)) is not None, "on unless turned off"
    monkeypatch.setenv(native_bpe.LIBRARY_ENV, "0")
    assert native_bpe.lazy_tokenizer_object(str(folder)) is None, "no encoder, nothing to spare the parse of"
    assert native_bpe.lazy_tokenizer_object(str(tmp_path / "absent")) is None


def _ahead(monkeypatch, tmp_path, folder):
    monkeypatch.delenv(native_bpe.LIBRARY_ENV, raising=False)
    monkeypatch.setenv("HALO_SCRATCH", str(tmp_path / "scratch"))
    monkeypatch.setattr(native_bpe, "_ahead", [])
    monkeypatch.setattr(native_bpe, "_read_ahead", {})
    native_bpe.build_ahead(str(folder))


def _arrow(tokenizer, texts):
    column = pa.chunked_array([pa.array(texts, pa.string())])
    return tokenize_text_arrow(column, tokenizer, 64, True, False, 2)


def test_the_arrow_encode_never_loads_the_vocabulary_and_matches_the_stock_ids(stock, tmp_path, monkeypatch):
    folder = _folder(stock, tmp_path)
    reference = _load(folder, lazy=False)
    _ahead(monkeypatch, tmp_path, folder)
    tokenizer = _load(folder)
    texts = [t for t in _TEXTS if t and len(t) < 200] * 3
    encoded = _arrow(tokenizer, texts)
    assert encoded is not None
    table, serialized = encoded
    backend = tokenizer.backend_tokenizer
    assert not backend.loaded, "no token id came from the full tokenizer"
    assert serialized == backend.header_text() + backend.digest()
    expected = [[*row[:63], reference.eos_token_id] for row in reference(texts)["input_ids"]]
    assert table["input_ids"].to_pylist() == expected


def test_a_row_the_encoder_leaves_to_the_stock_way_loads_the_vocabulary_and_matches(stock, tmp_path, monkeypatch):
    folder = _folder(stock, tmp_path)
    reference = _load(folder, lazy=False)
    _ahead(monkeypatch, tmp_path, folder)
    tokenizer = _load(folder)
    texts = [t for t in _TEXTS if t]  # holds pieces over the encoder's longest
    encoded = _arrow(tokenizer, texts)
    assert encoded is not None and tokenizer.backend_tokenizer.loaded
    expected = [[*row[:63], reference.eos_token_id] for row in reference(texts)["input_ids"]]
    assert encoded[0]["input_ids"].to_pylist() == expected


def test_a_header_edited_after_the_load_is_checked_against_the_file_as_before(stock, tmp_path, monkeypatch):
    folder = _folder(stock, tmp_path)
    reference = _load(folder, lazy=False)
    _ahead(monkeypatch, tmp_path, folder)
    tokenizer = _load(folder)
    tokenizer.backend_tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)  # not the file's text
    assert not tokenizer.backend_tokenizer.unchanged
    texts = [t for t in _TEXTS if t]
    encoded = _arrow(tokenizer, texts)
    assert encoded is not None and tokenizer.backend_tokenizer.loaded, "the full tokenizer made the tables' check"
    expected = [[*row[:63], reference.eos_token_id] for row in reference(texts)["input_ids"]]
    assert encoded[0]["input_ids"].to_pylist() == expected


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
