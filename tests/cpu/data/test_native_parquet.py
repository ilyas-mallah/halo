"""The native page decoder: its Snappy decoder against pyarrow's, the tables it decodes against pyarrow's for every layout it
reads, the files it refuses, and the hand over of its table to ``load_parquet_file``."""

import ctypes
import gc
import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset

from halo.data.sources import native_parquet, parquet_stream_cache
from halo.data.sources.native_parquet import SharedArena, decode_into
from halo.data.sources.parquet_page_groups import Uncovered
from halo.data.sources.parquet_stream_cache import identity_name, load_parquet_file

ROWS = 3000


@pytest.fixture(autouse=True)
def fresh(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "datasets-cache"))
    monkeypatch.setattr(native_parquet, "_adopted", {})
    yield


@pytest.fixture(scope="module")
def library():
    built = native_parquet._library()
    if built is None:
        pytest.skip("no C compiler")
    built.npq_snappy_decode.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
    built.npq_snappy_decode.restype = ctypes.c_int
    return built


def _texts(count=ROWS, seed=0, longest=600):
    rng = np.random.default_rng(seed)
    return ["".join(rng.choice(list("abcdé漢 \n"), rng.integers(0, longest))) for _ in range(count)]


def _strings(**columns) -> pa.Table:
    return pa.table({name: pa.array(values, pa.string()) for name, values in columns.items()})


def _decoded(path, threads=4) -> pa.Table:
    arena = SharedArena(os.path.getsize(path))
    decode_into(arena, str(path), threads)
    table = arena.table()
    assert table is not None
    return table


def _assert_same(got: pa.Table, expected: pa.Table) -> None:
    assert got.schema.equals(expected.schema, check_metadata=True)
    assert got.num_rows == expected.num_rows
    for name in expected.column_names:
        left, right = got.column(name).combine_chunks(), expected.column(name).combine_chunks()
        assert left.type == right.type and left.null_count == right.null_count and left.equals(right), name
    got.validate(full=True)


def _snappy(raw: bytes) -> bytes:
    return pa.compress(raw, codec="snappy", asbytes=True)


def _decode_block(library, block: bytes, size: int) -> bytes | None:
    out = ctypes.create_string_buffer(size + 64)
    return out.raw[:size] if library.npq_snappy_decode(block, len(block), out, size) == 0 else None


@pytest.mark.parametrize("kind", ["text", "zeros", "random", "tiny", "short_repeats", "long_repeats"])
def test_the_snappy_decoder_gives_back_what_pyarrow_compressed(library, kind):
    rng = np.random.default_rng(1)
    raw = {
        "text": " ".join(_texts(400, 2, 200)).encode(),
        "zeros": bytes(300_000),
        "random": rng.bytes(200_000),
        "tiny": b"x",
        "short_repeats": b"ab" * 40_000 + b"abc" * 30_000 + b"abcdefg" * 9_000,
        "long_repeats": (b"0123456789" * 7_000) + rng.bytes(1000) + (b"0123456789" * 7_000),
    }[kind]
    assert _decode_block(library, _snappy(raw), len(raw)) == raw


def test_the_snappy_decoder_refuses_what_is_not_the_block_it_was_told(library):
    raw = " ".join(_texts(100, 3, 200)).encode()
    block = _snappy(raw)
    assert _decode_block(library, block, len(raw) + 1) is None, "a length that is not the block's"
    assert _decode_block(library, block[:-3], len(raw)) is None, "a truncated block"
    assert _decode_block(library, block + b"\x00", len(raw)) is None, "bytes after the last element"
    assert _decode_block(library, b"", 0) is None
    assert _decode_block(library, b"\x05\x01\x01", 5) is None, "a copy before any output"


def test_a_mutated_snappy_block_never_writes_past_its_buffer(library):
    """A byte flipped anywhere either fails or decodes to the right length; the guard bytes after the buffer stay as they were."""
    rng = np.random.default_rng(4)
    raw = " ".join(_texts(60, 5, 150)).encode()
    block = bytearray(_snappy(raw))
    for _ in range(3000):
        mutated = bytearray(block)
        for _ in range(int(rng.integers(1, 4))):
            mutated[int(rng.integers(0, len(mutated)))] = int(rng.integers(0, 256))
        guard = ctypes.create_string_buffer(len(raw) + 64 + 256)
        ctypes.memset(guard, 0xAB, len(raw) + 64 + 256)
        library.npq_snappy_decode(bytes(mutated), len(mutated), guard, len(raw))
        assert guard.raw[len(raw) + 64 :] == b"\xab" * 256, "wrote beyond the slack"


WRITES = {
    "snappy_default": {"compression": "snappy"},
    "snappy_small_pages": {"compression": "snappy", "data_page_size": 4096},
    "uncompressed_plain": {"compression": "none", "use_dictionary": False},
    "uncompressed_dictionary": {"compression": "none"},
    "row_groups": {"compression": "snappy", "row_group_size": 700, "data_page_size": 8192},
    "no_statistics_crc": {"write_statistics": False, "write_page_checksum": True, "data_page_size": 4096},
}


@pytest.mark.parametrize("write", sorted(WRITES))
@pytest.mark.parametrize("threads", [1, 5])
def test_the_native_table_is_pyarrows(tmp_path, write, threads):
    texts = _texts()
    table = _strings(id=[f"row-{i}" for i in range(ROWS)], text=texts).replace_schema_metadata({"note": "kept"})
    path = tmp_path / "rows.parquet"
    pq.write_table(table, path, **WRITES[write])
    _assert_same(_decoded(path, threads), pq.read_table(path))


def test_a_dictionary_of_long_strings_decodes_to_more_bytes_than_its_page(tmp_path):
    """The indices of a dictionary page are bytes, its values are whole texts: the output outgrows the page that carries it."""
    pool = _texts(8, 6, 3000)
    table = _strings(label=[pool[i % 8] for i in range(ROWS)], text=_texts(ROWS, 7, 50))
    path = tmp_path / "rows.parquet"
    pq.write_table(table, path, data_page_size=2048)
    assert any("DICTIONARY" in str(enc) for enc in pq.ParquetFile(path).metadata.row_group(0).column(0).encodings)
    _assert_same(_decoded(path), pq.read_table(path))


def test_a_column_of_empty_strings_and_one_of_binary_decodes(tmp_path):
    table = pa.table(
        {
            "empty": pa.array([""] * 500, pa.string()),
            "blob": pa.array([bytes([i % 256]) * (i % 9) for i in range(500)], pa.binary()),
        }
    )
    path = tmp_path / "rows.parquet"
    pq.write_table(table, path)
    _assert_same(_decoded(path), pq.read_table(path))


def test_a_required_column_decodes(tmp_path):
    schema = pa.schema([pa.field("text", pa.string(), nullable=False)])
    path = tmp_path / "rows.parquet"
    pq.write_table(pa.table({"text": _texts(900)}, schema=schema), path, data_page_size=4096)
    _assert_same(_decoded(path), pq.read_table(path))


def test_the_table_stays_valid_when_the_arena_object_is_dropped(tmp_path):
    path = tmp_path / "rows.parquet"
    pq.write_table(_strings(text=_texts()), path)
    table = _decoded(path)
    gc.collect()
    _assert_same(table, pq.read_table(path))


def _refused(tmp_path, table, **options):
    path = tmp_path / "rows.parquet"
    pq.write_table(table, path, **options)
    with pytest.raises(Uncovered):
        decode_into(SharedArena(os.path.getsize(path)), str(path), 2)


def test_a_null_is_refused(tmp_path):
    _refused(tmp_path, pa.table({"text": pa.array(["a", None, "c"] * 300, pa.string())}))


def test_a_column_that_is_not_a_string_is_refused(tmp_path):
    _refused(tmp_path, pa.table({"text": _texts(200), "n": pa.array(range(200), pa.int64())}))
    _refused(tmp_path, pa.table({"text": pa.array(_texts(200), pa.large_string())}))


@pytest.mark.parametrize("options", [{"compression": "zstd"}, {"compression": "gzip"}, {"data_page_version": "2.0"}])
def test_a_codec_or_page_version_the_decoder_does_not_read_is_refused(tmp_path, options):
    _refused(tmp_path, _strings(text=_texts(500)), **options)


def test_an_arena_too_small_for_the_pages_is_refused(tmp_path):
    path = tmp_path / "rows.parquet"
    pq.write_table(_strings(text=_texts()), path)
    arena = SharedArena(os.path.getsize(path))
    arena.capacity = 1000
    with pytest.raises(Uncovered):
        decode_into(arena, str(path), 3)
    assert arena.table() is None, "a refused decode publishes nothing"


def test_a_file_cut_short_is_not_decoded(tmp_path):
    path = tmp_path / "rows.parquet"
    pq.write_table(_strings(text=_texts()), path)
    path.write_bytes(path.read_bytes()[: os.path.getsize(path) // 2])
    with pytest.raises(Exception):  # noqa: B017  the footer is gone, whatever pyarrow calls it
        decode_into(SharedArena(os.path.getsize(path)), str(path), 2)


def test_a_page_whose_body_lies_beyond_the_file_is_corrupt(tmp_path, library):
    """The page table is the caller's, the file is not: a body past the end of the file stops the decode."""
    path = tmp_path / "rows.parquet"
    pq.write_table(_strings(text=_texts(300)), path)
    arena = SharedArena(os.path.getsize(path))
    plan = native_parquet.PageGroupReader(str(path)).native_plan()[0]
    plan[-1]["body"] = os.path.getsize(path) + 10
    pages = (native_parquet._Page * len(plan))(*(native_parquet._Page(**{**p, "pad": 0}) for p in plan))
    out = (native_parquet._Out * len(plan))()
    used = ctypes.c_size_t()
    status = library.npq_decode(
        os.fsencode(str(path)),
        pages,
        len(plan),
        arena.address + native_parquet._ARENA_AT,
        arena.capacity,
        out,
        2,
        ctypes.byref(used),
    )
    assert status != 0


def test_the_input_overlap_off_switch_leaves_the_native_decoder_unused(tmp_path, monkeypatch):
    monkeypatch.setenv(native_parquet.ENV, "0")
    assert not native_parquet.enabled()
    monkeypatch.setenv(native_parquet.ENV, "1")
    assert native_parquet.enabled()


def test_an_adopted_table_is_what_load_parquet_file_returns_and_no_cache_is_written(tmp_path):
    path = tmp_path / "rows.parquet"
    table = _strings(id=[str(i) for i in range(ROWS)], text=_texts())
    pq.write_table(table, path)
    native_parquet.adopt(identity_name(str(path)), _decoded(path))

    dataset = load_parquet_file(str(path))

    assert isinstance(dataset, Dataset) and dataset.cache_files == []
    assert dataset["text"] == table.column("text").to_pylist()
    assert not os.path.exists(tmp_path / "datasets-cache"), "the adopted table was loaded through the cache"
    again = load_parquet_file(str(path))  # adopted once: the next load is the cache's
    assert again["text"] == dataset["text"] and again.cache_files


def test_a_table_adopted_for_another_file_is_not_returned(tmp_path):
    first, second = tmp_path / "first.parquet", tmp_path / "second.parquet"
    pq.write_table(_strings(text=["first"] * 10), first)
    pq.write_table(_strings(text=["second"] * 10), second)
    native_parquet.adopt(identity_name(str(first)), _decoded(first))

    assert load_parquet_file(str(second))["text"] == ["second"] * 10
    assert load_parquet_file(str(first))["text"] == ["first"] * 10


def test_a_file_changed_after_it_was_decoded_is_decoded_again(tmp_path):
    path = tmp_path / "rows.parquet"
    pq.write_table(_strings(text=["old"] * 10), path)
    native_parquet.adopt(identity_name(str(path)), _decoded(path))
    pq.write_table(_strings(text=["new rows"] * 12), path)

    assert load_parquet_file(str(path))["text"] == ["new rows"] * 12


def test_the_stream_cache_is_still_the_path_of_a_file_nothing_adopted(tmp_path):
    path = tmp_path / "rows.parquet"
    pq.write_table(_strings(text=_texts(100)), path)
    assert parquet_stream_cache.load_parquet_file(str(path)).cache_files


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
