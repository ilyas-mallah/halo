"""The tokenizer load's keywords: the legacy added-token map is supplied only where the saved config has none."""

import json
import logging
from types import SimpleNamespace

import pytest
from datasets import Dataset

from halo.data.preprocessed import prepare_dataset_tool, tokenization
from tests.common.tiny_models import word_level_tokenizer

WORDS = ("hello", "world")
TEXTS = ("hello world", "world hello hello", "", "unlisted")


def _saved(directory, *, with_map: bool):
    """A real fast tokenizer saved as its own directory; a map written into the config when ``with_map``."""
    tokenizer = word_level_tokenizer(WORDS)
    tokenizer.save_pretrained(str(directory))
    assert len(tokenizer.added_tokens_decoder) == 2, "the tokens the saved config leaves out"
    if with_map:
        path = directory / "tokenizer_config.json"
        saved = json.loads(path.read_text())
        saved["added_tokens_decoder"] = {
            index: {"content": str(token), "lstrip": False, "normalized": False, "rstrip": False, "special": True}
            for index, token in tokenizer.added_tokens_decoder.items()
        }
        path.write_text(json.dumps(saved))
    return directory, tokenizer


def test_a_saved_config_without_the_map_is_passed_an_empty_one(tmp_path):
    """The branch `from_pretrained` takes then parses the whole tokenizer.json for a map the file already holds."""
    directory, _ = _saved(tmp_path, with_map=False)
    assert "added_tokens_decoder" not in json.loads((directory / "tokenizer_config.json").read_text())
    assert prepare_dataset_tool._tokenizer_load_kwargs(str(directory), False) == {
        "trust_remote_code": False,
        "added_tokens_decoder": {},
    }


def test_a_saved_config_with_the_map_is_passed_nothing_extra(tmp_path):
    """Its tokens would not be the ones the file alone gives, so the load is left as it was."""
    directory, _ = _saved(tmp_path, with_map=True)
    assert "added_tokens_decoder" in json.loads((directory / "tokenizer_config.json").read_text())
    assert prepare_dataset_tool._tokenizer_load_kwargs(str(directory), False) == {"trust_remote_code": False}


def test_a_hub_id_is_passed_only_the_flag():
    """Nothing to read before the download, so the load is left as it was."""
    assert prepare_dataset_tool._tokenizer_load_kwargs("mistralai/Mistral-Small-4-119B-2603", True) == {
        "trust_remote_code": True
    }


def test_skipping_the_read_leaves_every_id_and_the_vocabulary_as_the_file_has_them(tmp_path):
    directory, saved = _saved(tmp_path, with_map=False)
    load = prepare_dataset_tool.AutoTokenizer.from_pretrained
    skipped = load(str(directory), **prepare_dataset_tool._tokenizer_load_kwargs(str(directory), False))
    stock = load(str(directory))
    assert [skipped(text)["input_ids"] for text in TEXTS] == [stock(text)["input_ids"] for text in TEXTS]
    assert [skipped(text)["input_ids"] for text in TEXTS] == [saved(text)["input_ids"] for text in TEXTS]
    assert len(skipped) == len(stock) and skipped.vocab_size == stock.vocab_size
    assert skipped.all_special_ids == stock.all_special_ids
    assert skipped.added_tokens_decoder.keys() == stock.added_tokens_decoder.keys()
    assert skipped.backend_tokenizer.to_str() == stock.backend_tokenizer.to_str()


def test_a_chat_mode_bake_says_the_compiled_encoder_does_not_serve_it(caplog):
    caplog.set_level(logging.INFO, logger=tokenization.logger.name)
    rows = Dataset.from_dict({"text": ["a"]})
    assert tokenization._tokenize_arrow_dataset(rows, None, SimpleNamespace(mode="chat"), 1) is None
    assert "compiled encoder serves text rows only, chat rows" in caplog.text


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
