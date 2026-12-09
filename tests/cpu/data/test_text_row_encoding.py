#!/usr/bin/env python
"""The raw-text map encodes through the offset free Rust call and gives the ids of the tokenizer's own call, with a
trailing EOS and the typed rejection row for empty text."""

from dataclasses import replace

import pyarrow as pa
import pytest
from datasets import Dataset
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline.text_rows import _build_token_columns, build_text_batch_processor, build_text_encoder
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.preparation import preprocess_dataset
from halo.data.preprocessed.tokenization import _tokenize_arrow_dataset, tokenize_dataset

_WORDS = ["alpha", "beta", "gamma", "delta", "<unk>"]


def _fast_tokenizer() -> PreTrainedTokenizerFast:
    backend = Tokenizer(models.WordLevel({word: i for i, word in enumerate(_WORDS)}, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>", eos_token="<unk>")


@pytest.mark.parametrize("text", ["alpha beta gamma", "delta " * 500, "alpha unseen words here", "   ", "a\nb\tc"])
def test_text_encoder_matches_the_tokenizer_call(text):
    tokenizer = _fast_tokenizer()
    expected = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
    assert build_text_encoder(tokenizer)([text, text]) == [expected, expected]


class _BetaFirst(PreTrainedTokenizerFast):
    def __call__(self, text=None, **kwargs):
        return super().__call__(f"beta {text}", **kwargs)


class _BetaInside(PreTrainedTokenizerFast):
    """Inherits ``__call__`` and changes the text in the steps it goes through."""

    def _encode_plus(self, text, *args, **kwargs):
        return super()._encode_plus(f"beta {text}", *args, **kwargs)

    def _batch_encode_plus(self, texts, *args, **kwargs):
        return super()._batch_encode_plus([f"beta {text}" for text in texts], *args, **kwargs)


def test_a_subclass_that_changes_a_step_of_its_call_is_called_text_by_text():
    """The encoder and the text map must give what the wrapper's own call gives, not what its backend gives."""
    inside = _BetaInside(tokenizer_object=_fast_tokenizer().backend_tokenizer, unk_token="<unk>", eos_token="<unk>")
    assert inside("alpha", add_special_tokens=False)["input_ids"] == [1, 0], "the override is on the call's way"
    assert build_text_encoder(inside)(["alpha", "gamma"]) == [[1, 0], [1, 2]]
    rows = build_text_batch_processor(inside, 8, append_eos=False)({"text": ["alpha", "gamma"]})
    assert rows.to_pydict()["input_ids"] == [[1, 0], [1, 2]]


def test_text_encoder_leaves_a_setting_or_an_override_to_the_tokenizer_call():
    """A preset truncation, a ``split_special_tokens`` the wrapper syncs into the backend before each encode, and an
    overridden ``__call__`` all change what the direct call would return."""
    splitting = _fast_tokenizer()
    splitting.add_special_tokens({"additional_special_tokens": ["[ADD]"]})
    splitting.split_special_tokens = True
    truncating = _fast_tokenizer()
    truncating.backend_tokenizer.enable_truncation(2)
    overridden = _BetaFirst(tokenizer_object=_fast_tokenizer().backend_tokenizer, unk_token="<unk>", eos_token="<unk>")
    for tokenizer in (splitting, truncating, overridden):
        texts = ["alpha [ADD] beta"]
        assert build_text_encoder(tokenizer)(texts) == [
            tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"] for text in texts
        ]


def test_text_batch_processor_appends_eos_and_rejects_empty_or_missing_text():
    process = build_text_batch_processor(_fast_tokenizer(), 8, truncate=False)
    batch = process({"text": ["alpha beta", "", None, "gamma"]})
    assert batch.to_pydict() == {
        "input_ids": [[0, 1, 4], [0], [0], [2, 4]],
        "attention_mask": [[1, 1, 1], [0], [0], [1, 1]],
    }


def test_text_batch_processor_keeps_the_eos_slot_when_truncating():
    process = build_text_batch_processor(_fast_tokenizer(), 4)
    assert process({"text": ["alpha beta gamma delta alpha"]}).to_pydict()["input_ids"] == [[0, 1, 2, 4]]


def test_text_batch_processor_stores_the_mask_a_byte_a_value():
    table = build_text_batch_processor(_fast_tokenizer(), 8, truncate=False)({"text": ["alpha beta", ""]})
    assert table.schema.field("attention_mask").type.value_type == pa.int8()
    assert table.to_pydict()["attention_mask"] == [[1, 1, 1], [0]]


def test_token_columns_store_the_ids_at_the_base_width():
    """A 64 bit id column doubles the artifact, where the base's row dicts stored 32 bit ids; only a vocabulary that
    needs the wide type keeps it."""
    assert _build_token_columns([[0, 1], [2]], [True, False]).schema.field("input_ids").type.value_type == pa.int32()
    assert _build_token_columns([[2**31]], [False]).schema.field("input_ids").type.value_type == pa.int64()


def test_a_missing_text_field_still_names_the_setting():
    """The base's row.get(text_field) rejected every row, and the bake's empty-split error named the field setting; a
    bare KeyError off the batch loses that."""
    config = PreprocessingConfig(model_name_or_path="local", mode="text", max_length=8, num_proc=1)
    with pytest.raises(ValueError, match="text_field"):
        tokenize_dataset(Dataset.from_dict({"doc": ["alpha", "beta"]}), _fast_tokenizer(), config)


def test_two_vocabularies_in_one_cache_dir_keep_their_own_ids(monkeypatch, tmp_path):
    """The map's cache key carries the tokenizer: one shared cache dir served the first vocabulary's ids to a second
    bake of the same rows."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    config = PreprocessingConfig(
        model_name_or_path="local", mode="text", max_length=8, append_eos=False, pack_sequences=True, num_proc=1
    )

    def baked(x_id):
        backend = Tokenizer(models.WordLevel({"<unk>": 0, "x": x_id, "y": 3 - x_id}, unk_token="<unk>"))
        backend.pre_tokenizer = pre_tokenizers.Whitespace()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>")
        return tokenize_dataset(Dataset.from_dict({"text": ["x y"]}), tokenizer, config)["input_ids"][0]

    assert baked(1) == [1, 2]
    assert baked(2) == [2, 1]


def test_a_text_bake_keeps_no_source_column_and_no_mask_a_pack_drops(monkeypatch, tmp_path):
    """From the entry point: the map keeps no column of its input, a padded artifact stores the ids and the mask, and a
    packed one stores the ids alone, since the pack drops the mask two steps later."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    dataset = Dataset.from_dict({"doc_id": [7, 8], "text": ["alpha beta", ""]})
    config = PreprocessingConfig(model_name_or_path="local", mode="text", max_length=8)

    def baked(**knobs):
        return preprocess_dataset(dataset, _fast_tokenizer(), replace(config, **knobs))["train"]

    assert baked(pack_sequences=False).to_dict() == {"input_ids": [[0, 1, 4]], "attention_mask": [[1, 1, 1]]}
    assert list(baked(pack_sequences=True).column_names) == ["input_ids", "seq_lengths"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_a_chat_mode_bake_says_it_does_not_take_the_compiled_stack(caplog):
    config = PreprocessingConfig(model_name_or_path="local", mode="chat", max_length=8, num_proc=1)
    with caplog.at_level("INFO", logger="halo.data.preprocessed.tokenization"):
        assert _tokenize_arrow_dataset(Dataset.from_dict({"text": ["alpha"]}), _fast_tokenizer(), config, 1) is None
    assert "chat mode bake tokenizes the stock way" in caplog.text


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
