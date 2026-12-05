#!/usr/bin/env python
"""Rows a web text sample holds bake through the page map, the saved encoder and the pack inside the map to the rows
the stock read gives on the stock encoder: for a trained tokenizer of Qwen's grammar under NFC, and for the real Qwen3
tokenizer when its snapshot is cached."""

import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import load_dataset
from huggingface_hub import try_to_load_from_cache
from tokenizers import normalizers
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline import native_bpe, parquet_pages
from halo.data.pipeline.coordinated_map import PACK_BATCH_ROWS
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.preparation import preprocess_dataset
from halo.data.preprocessed.prepare_dataset_tool import load_tokenizer
from tests.common.models import QWEN3_4B_INSTRUCT
from tests.common.tokenizers import skip_uncached
from tests.cpu.data.test_native_bpe import _NFC, _QWEN, _tokenizer

pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs a C compiler")

_QWEN3_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
# Each row is NFC as written and holds no piece over the encoder's 1 KiB cap, so none may leave the C encoder.
_WEB_ROWS = [
    "naïve café Ünïcode Ελληνικός λόγος σοφός ΟΔΟΣ İstanbul ılık кириллица ٣٤٥ १२३",
    "中文字符 日本語のテキスト 한국어 ไทย हिन्दी العربية עברית 😀👍🏽 x² H₂O ½",
    "trailing spaces  \nand tabs\t\n\r\nthen   \n\n  an indented line \n",
    "   ",
    "\n\n",
    chr(0xFEFF) + "a byte order mark, zero" + chr(0x200B) + "width" + chr(0x200D) + " marks " + chr(0x200C),
    "a document over one kibibyte: " + "words and numbers 12345, http://example.com/a?b=c&d=e " * 40,
    "added tokens in text: <|im_start|>user hi<|im_end|> <|endoftext|> <|im_start <|start|>x<|end|>",
]


def _trained(tmp_path) -> Path:
    backend = _tokenizer(_QWEN, False, _NFC)
    PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<|end|>").save_pretrained(tmp_path / "tokenizer")
    return tmp_path / "tokenizer"


def _qwen3(tmp_path) -> Path:
    file = try_to_load_from_cache(QWEN3_4B_INSTRUCT, "tokenizer.json", revision=_QWEN3_REVISION)
    if not isinstance(file, str):
        skip_uncached(QWEN3_4B_INSTRUCT, "tokenizer", _QWEN3_REVISION)
    return Path(file).parent


@pytest.mark.parametrize("packed", [True, False], ids=["packed", "rows-and-masks"])
@pytest.mark.parametrize("folder_of", [_trained, _qwen3], ids=["trained", "qwen3"])
def test_web_rows_bake_on_the_saved_encoder_to_the_stock_rows(folder_of, packed, tmp_path, monkeypatch):
    monkeypatch.delenv(native_bpe.LIBRARY_ENV, raising=False)
    monkeypatch.setenv("HALO_SCRATCH", str(tmp_path / "scratch"))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    assert all(normalizers.NFC().normalize_str(row) == row for row in _WEB_ROWS), "control: NFC keeps every row"
    texts = _WEB_ROWS * (2 * PACK_BATCH_ROWS // len(_WEB_ROWS) + 1)
    path = str(tmp_path / "in.parquet")
    pq.write_table(pa.table({"text": texts}), path, row_group_size=700, data_page_size=4096)
    config = PreprocessingConfig(
        model_name_or_path=str(folder_of(tmp_path)), mode="text", pack_sequences=packed, max_length=64, num_proc=3
    )
    maps, tokenize = [], parquet_pages.ParquetPages.tokenize

    def traced(self, *args, beside=None, **kwargs):
        rows = tokenize(self, *args, beside=beside, **kwargs)
        maps.append((beside is not None, rows is not None))
        return rows

    monkeypatch.setattr(parquet_pages.ParquetPages, "tokenize", traced)

    def bake(dataset) -> dict[str, list]:
        return preprocess_dataset(dataset, load_tokenizer(config), config)["train"].with_format(None)[:]

    first, second = (bake(parquet_pages.open_parquet_pages(path)) for _ in range(2))
    # The C encoder covers the tokenizer and took every batch: the second map ran on the saved one and was kept.
    assert maps == [(False, True), (True, True)]
    monkeypatch.setenv(native_bpe.LIBRARY_ENV, "0")
    stock = bake(load_dataset("parquet", data_files=path, split="train", cache_dir=str(tmp_path / "hf")))
    assert set(stock) == ({"input_ids", "seq_lengths"} if packed else {"input_ids", "attention_mask"})
    assert first == second == stock


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
