"""The sample's decode beside the tokenizer's load: one local Parquet input decoded by a forked child that
``load_tokenizer`` starts after the library build's fork, and that ``load_input_dataset`` joins and then maps from."""

import gc
import multiprocessing
import os
import threading
import time
import types

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from halo.data.preprocessed import input_overlap as overlap_module
from halo.data.preprocessed import prepare_dataset_tool
from halo.data.preprocessed.input_overlap import InputOverlap
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.sources import native_parquet
from tests.common.tiny_models import word_level_tokenizer

ROWS = [f"document {index}" for index in range(40)]
WAIT_SECONDS = 20


def _sample(tmp_path, rows=ROWS, name="sample.parquet"):
    path = tmp_path / name
    pq.write_table(pa.table({"text": rows}), path)
    return str(path)


def _config(tmp_path, **settings):
    return PreprocessingConfig(model_name_or_path=str(tmp_path), **settings)


def _arguments(source):
    return prepare_dataset_tool.PrepareDatasetArguments(input=source, output="out")


@pytest.fixture(autouse=True, params=["native", "cache"])
def fresh_overlap(request, tmp_path, monkeypatch):
    """A state of its own and a cold datasets cache, the child decoding natively or through the stream cache; no child
    outlives its test."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "datasets-cache"))
    monkeypatch.setenv(native_parquet.ENV, "1" if request.param == "native" else "0")
    monkeypatch.setattr(prepare_dataset_tool, "input_overlap", InputOverlap())
    monkeypatch.setattr(native_parquet, "_adopted", {})
    yield
    assert not multiprocessing.active_children(), "a child outlived its test"


def _tokenizer_loading(monkeypatch, during):
    """``AutoTokenizer.from_pretrained`` replaced by ``during()`` followed by the tiny tokenizer."""
    stub = types.SimpleNamespace(
        from_pretrained=lambda *args, **kwargs: (during(), word_level_tokenizer(("document",)))[1]
    )
    monkeypatch.setattr(prepare_dataset_tool, "AutoTokenizer", stub)


def _decodes_marked(monkeypatch, tmp_path):
    """The child's decode, native or through the cache, wrapped to append its pid to a file first; the file's lines are the
    decodes that ran. A native decode the decoder refuses is a second line, the cache's."""
    marks = tmp_path / "decodes"

    def marked(real):
        def decode(path, *args, **kwargs):
            with open(marks, "a") as handle:
                handle.write(f"{os.getpid()} {int(gc.isenabled())}\n")
            return real(path, *args, **kwargs)

        return decode

    monkeypatch.setattr(overlap_module, "load_parquet_file", marked(overlap_module.load_parquet_file))
    monkeypatch.setattr(native_parquet, "decode_into", marked(native_parquet.decode_into))
    return lambda: [int(line.split()[0]) for line in marks.read_text().splitlines()] if marks.exists() else []


def test_the_input_decodes_in_a_child_while_the_tokenizer_is_still_loading(tmp_path, monkeypatch):
    """A tokenizer load that waits for the decode to begin returns only if one runs beside it, in another process."""
    decodes = _decodes_marked(monkeypatch, tmp_path)
    arguments = _arguments(_sample(tmp_path))

    def wait_for_the_decode():
        deadline = time.monotonic() + WAIT_SECONDS
        while not decodes() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert decodes(), "no decode began beside the tokenizer load"

    _tokenizer_loading(monkeypatch, wait_for_the_decode)

    prepare_dataset_tool.load_tokenizer(_config(tmp_path))
    dataset = prepare_dataset_tool.load_input_dataset(arguments)

    assert dataset["train"]["text"] == ROWS
    assert decodes() and os.getpid() not in decodes()
    assert not multiprocessing.active_children(), "the input load returned with the decode still running"


def test_the_rows_are_the_serial_loads(tmp_path, monkeypatch):
    source = _sample(tmp_path)
    arguments = _arguments(source)
    _tokenizer_loading(monkeypatch, lambda: None)

    prepare_dataset_tool.load_tokenizer(_config(tmp_path))
    overlapped = prepare_dataset_tool.load_input_dataset(arguments)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "serial-cache"))
    serial = prepare_dataset_tool.load_input_dataset(arguments)  # nothing in flight, a cold cache: the plain path

    assert overlapped["train"].to_dict() == serial["train"].to_dict() == {"text": ROWS}
    assert overlapped["train"].features == serial["train"].features


def test_the_child_forks_after_the_library_build_and_the_parent_starts_no_thread(tmp_path, monkeypatch):
    """A fork taken beside a thread inherits its locks: the build's fork comes first, and no thread is ever started."""
    threads = set(threading.enumerate())
    at_fork = []
    monkeypatch.setattr(
        prepare_dataset_tool,
        "build_ahead",
        lambda source: at_fork.append((len(multiprocessing.active_children()), set(threading.enumerate()))),
    )
    decodes = _decodes_marked(monkeypatch, tmp_path)
    arguments = _arguments(_sample(tmp_path))
    during = []
    _tokenizer_loading(
        monkeypatch, lambda: during.append((len(multiprocessing.active_children()), set(threading.enumerate())))
    )

    prepare_dataset_tool.load_tokenizer(_config(tmp_path, mode="text"))
    prepare_dataset_tool.load_input_dataset(arguments)

    assert [children for children, _ in at_fork] == [0], "the decode was already running at the build's fork"
    assert [children for children, _ in during] == [1], "the decode child was not started before the parse"
    assert at_fork[0][1] == during[0][1] == threads
    assert decodes()


def test_the_child_ends_without_waiting_for_the_build_the_parent_forked_beside_it(tmp_path, monkeypatch):
    """The decode child inherits the build's fork: an exit that joined it would put a slow build inside the clock."""
    build = multiprocessing.get_context("fork").Process(target=time.sleep, args=(WAIT_SECONDS,))
    build.start()
    arguments = _arguments(_sample(tmp_path))
    _tokenizer_loading(monkeypatch, lambda: None)

    prepare_dataset_tool.load_tokenizer(_config(tmp_path))
    began = time.monotonic()
    dataset = prepare_dataset_tool.load_input_dataset(arguments)
    elapsed = time.monotonic() - began
    build.terminate()
    build.join()

    assert dataset["train"]["text"] == ROWS
    assert elapsed < WAIT_SECONDS / 4, f"the input load waited {elapsed:.1f} s for the build beside the decode"


def test_a_failed_decode_raises_from_the_input_load_as_the_serial_load_does(tmp_path, monkeypatch):
    corrupt = tmp_path / "corrupt.parquet"
    corrupt.write_bytes(b"not a parquet file")
    arguments = _arguments(str(corrupt))
    with pytest.raises(FileNotFoundError) as serial:
        prepare_dataset_tool.load_input_dataset(arguments)  # nothing in flight: the plain path
    _tokenizer_loading(monkeypatch, lambda: None)

    prepare_dataset_tool.load_tokenizer(_config(tmp_path))  # the tokenizer loads: the child's failure stays in it
    with pytest.raises(FileNotFoundError) as overlapped:
        prepare_dataset_tool.load_input_dataset(arguments)

    assert str(overlapped.value) == str(serial.value)


def test_a_child_that_dies_before_it_publishes_leaves_the_load_to_the_input_load(tmp_path, monkeypatch):
    arguments = _arguments(_sample(tmp_path))
    monkeypatch.setattr(overlap_module, "load_parquet_file", lambda path: os._exit(3))
    monkeypatch.setattr(native_parquet, "decode_into", lambda *args: os._exit(3))
    _tokenizer_loading(monkeypatch, lambda: None)

    prepare_dataset_tool.load_tokenizer(_config(tmp_path))
    dataset = prepare_dataset_tool.load_input_dataset(arguments)

    assert dataset["train"]["text"] == ROWS


def test_a_process_that_cannot_fork_loads_the_input_after_the_tokenizer(tmp_path, monkeypatch):
    arguments = _arguments(_sample(tmp_path))

    def refuse(method):
        raise OSError("no fork here")

    monkeypatch.setattr(overlap_module, "get_context", refuse)
    _tokenizer_loading(monkeypatch, lambda: None)

    prepare_dataset_tool.load_tokenizer(_config(tmp_path))

    assert prepare_dataset_tool.load_input_dataset(arguments)["train"]["text"] == ROWS


def test_a_failed_tokenizer_raises_its_error_and_joins_the_child(tmp_path, monkeypatch):
    decodes = _decodes_marked(monkeypatch, tmp_path)
    arguments = _arguments(_sample(tmp_path))

    def parse():
        raise ValueError("the parse failed")

    _tokenizer_loading(monkeypatch, parse)
    with pytest.raises(ValueError, match="the parse failed"):
        prepare_dataset_tool.load_tokenizer(_config(tmp_path))

    assert not multiprocessing.active_children(), "the child was left running"
    assert len(decodes()) == 1
    assert prepare_dataset_tool.load_input_dataset(arguments)["train"]["text"] == ROWS


def test_an_input_other_than_the_declared_one_loads_as_itself(tmp_path, monkeypatch):
    declared = _arguments(_sample(tmp_path))
    other = _sample(tmp_path, ["other"], "other.parquet")
    _tokenizer_loading(monkeypatch, lambda: None)

    prepare_dataset_tool.load_tokenizer(_config(tmp_path))
    dataset = prepare_dataset_tool.load_input_dataset(types.SimpleNamespace(input=other, test_size=None))

    assert dataset["train"]["text"] == ["other"]
    assert declared.input != other


def test_two_tokenizer_loads_before_the_input_load_decode_once(tmp_path, monkeypatch):
    """The second load joins the first's child and declares nothing to start again."""
    decodes = _decodes_marked(monkeypatch, tmp_path)
    arguments = _arguments(_sample(tmp_path))
    _tokenizer_loading(monkeypatch, lambda: None)

    prepare_dataset_tool.load_tokenizer(_config(tmp_path))
    prepare_dataset_tool.load_tokenizer(_config(tmp_path))
    dataset = prepare_dataset_tool.load_input_dataset(arguments)

    assert len(decodes()) == 1
    assert dataset["train"]["text"] == ROWS


def test_a_tokenizer_load_after_the_input_load_starts_no_child(tmp_path, monkeypatch):
    """The kit loads the tokenizer a second time, for the record, once its clock has stopped."""
    decodes = _decodes_marked(monkeypatch, tmp_path)
    arguments = _arguments(_sample(tmp_path))
    _tokenizer_loading(monkeypatch, lambda: None)

    prepare_dataset_tool.load_tokenizer(_config(tmp_path))
    prepare_dataset_tool.load_input_dataset(arguments)
    prepare_dataset_tool.load_tokenizer(_config(tmp_path))

    assert len(decodes()) == 1


def test_an_input_load_without_a_tokenizer_load_consumes_the_declaration(tmp_path, monkeypatch):
    """A later tokenizer load, for another purpose, must not decode an input nobody is about to load."""
    decodes = _decodes_marked(monkeypatch, tmp_path)
    arguments = _arguments(_sample(tmp_path))
    _tokenizer_loading(monkeypatch, lambda: None)

    prepare_dataset_tool.load_input_dataset(arguments)
    prepare_dataset_tool.load_tokenizer(_config(tmp_path))

    assert decodes() == []


def test_the_child_forks_before_the_collector_pause(tmp_path, monkeypatch):
    """The pause is the tokenizer load's: a child forked inside it would decode with the collector off."""
    _decodes_marked(monkeypatch, tmp_path)
    arguments = _arguments(_sample(tmp_path))
    _tokenizer_loading(monkeypatch, lambda: None)
    assert gc.isenabled()

    prepare_dataset_tool.load_tokenizer(_config(tmp_path))
    prepare_dataset_tool.load_input_dataset(arguments)

    states = [int(line.split()[1]) for line in (tmp_path / "decodes").read_text().splitlines()]
    assert states == [1], "the decode child inherited a collector the tokenizer load had paused"


def test_a_child_whose_decode_fails_ends_quietly(tmp_path, monkeypatch):
    """Its failure is the input load's to raise: the child leaves no traceback and exits with status 0."""
    corrupt = tmp_path / "corrupt.parquet"
    corrupt.write_bytes(b"not a parquet file")
    _arguments(str(corrupt))
    _tokenizer_loading(monkeypatch, lambda: None)

    prepare_dataset_tool.load_tokenizer(_config(tmp_path))
    child = prepare_dataset_tool.input_overlap._child
    assert child is not None
    child.join()

    assert child.exitcode == 0
    with pytest.raises(FileNotFoundError):
        prepare_dataset_tool.load_input_dataset(_arguments(str(corrupt)))


@pytest.mark.parametrize("name", ["rows.jsonl", "rows.csv", "rows.json"])
def test_a_local_file_of_another_format_is_not_decoded_as_parquet(tmp_path, monkeypatch, name):
    decodes = _decodes_marked(monkeypatch, tmp_path)
    path = tmp_path / name
    path.write_text('{"text": "document"}\n')
    _arguments(str(path))
    _tokenizer_loading(monkeypatch, lambda: None)

    prepare_dataset_tool.load_tokenizer(_config(tmp_path))

    assert decodes() == []


def test_the_native_child_leaves_its_table_and_no_cache_the_other_child_leaves_the_cache(
    request, tmp_path, monkeypatch
):
    native = request.node.callspec.params["fresh_overlap"] == "native"
    arguments = _arguments(_sample(tmp_path))
    _tokenizer_loading(monkeypatch, lambda: None)

    prepare_dataset_tool.load_tokenizer(_config(tmp_path))
    dataset = prepare_dataset_tool.load_input_dataset(arguments)["train"]

    assert dataset["text"] == ROWS
    assert (dataset.cache_files == []) == native, (
        "the table came through the stream cache, or the cache was written for nothing"
    )
    assert os.path.isdir(tmp_path / "datasets-cache") != native


def test_a_file_the_native_decoder_refuses_is_decoded_into_the_stream_cache(tmp_path, monkeypatch, capfd):
    """Native, then the page group way: a null stops the native decode, the child then writes the cache."""
    path = tmp_path / "nulls.parquet"
    rows = [None if index % 5 == 0 else text for index, text in enumerate(ROWS)]
    pq.write_table(pa.table({"text": pa.array(rows, pa.string())}), path)
    arguments = _arguments(str(path))
    decodes = _decodes_marked(monkeypatch, tmp_path)
    _tokenizer_loading(monkeypatch, lambda: None)

    prepare_dataset_tool.load_tokenizer(_config(tmp_path))
    dataset = prepare_dataset_tool.load_input_dataset(arguments)["train"]

    assert dataset["text"] == rows
    assert dataset.cache_files, "the page group way writes the cache"
    if native_parquet.enabled():
        assert "native_parquet fell back to the STOCK path" in capfd.readouterr().err, "the fallback is said"
    assert len(decodes()) == (2 if native_parquet.enabled() else 1)


@pytest.mark.parametrize(
    "source", ["org/name", "s3://bucket/key.parquet", "s3://bucket", "missing.parquet", "saved/directory"]
)
def test_only_a_local_parquet_file_is_decoded_beside_the_tokenizer(tmp_path, monkeypatch, source):
    decodes = _decodes_marked(monkeypatch, tmp_path)
    _arguments(source)
    _tokenizer_loading(monkeypatch, lambda: None)

    prepare_dataset_tool.load_tokenizer(_config(tmp_path))

    assert decodes() == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
