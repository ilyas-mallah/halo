#!/usr/bin/env python
"""The compiled byte level encoder gives the stock tokenizer's ids on the o200k split grammar it covers, with and
without the whole word lookup, around added tokens, and leaves every other configuration to the stock path."""

import contextlib
import ctypes
import json
import multiprocessing
import os
import pickle
import shutil
import signal
import subprocess
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
from datasets import Dataset
from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, processors, trainers
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline import compiled_library, native_bpe, native_bpe_classes, native_bpe_json, native_bpe_tables
from halo.data.pipeline.text_rows import build_text_batch_processor
from halo.data.preprocessed import tokenization
from halo.data.preprocessed.metadata import PreprocessingConfig

pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs a C compiler")

_CORPUS = [
    "The quick brown fox jumps over the lazy dog. It's 2024, we'll see 12345 items!",
    "HelloWORLD McDonald's DON'T they're I've naïve café ǅungla İstanbul ΣΊΣΥΦΟΣ кириллица",
    "中文字符 日本語のテキスト 한국어 ไทย हिन्दी العربية 😀👍🏽 \t\n\r\n  spaces   and\ttabs",
    "é ä ½ Ⅻ ٣٤٥ x² H₂O http://example.com/a?b=c <html></div> ===== ----- ____",
] * 20
_ADDED = ["<|start|>", "<|end|>", "[INST]", "<s>", "</s>", "<|im|>", "<", "<|endoftext|>", "<|im_start|>"]
_TEXTS = [
    "",
    " ",
    "a",
    "'s",
    "Hello WORLD, it's McDonald'S and DON'T we'll x'ſ",
    "HelloWORLD camelCaseWord ALLCAPS123 ǅungla ʰello ﬁne",
    "1234567 3.14 ٣٤٥ Ⅻ ½ ²³ १२३ 99 bottles",
    "  leading and trailing  ",
    "a\n\nb \n c\t\n\r\nd   e　f g\u0085h\x0bi\x0c",
    "é ́abc  ́ ä́ naïve",
    "😀👍🏽👨‍👩‍👧🇳🇱 中文字符 日本語 한국어 ไทย हिन्दी العربية עברית",
    "?!\n/ ...// \r\n/ <html></div> A.B.C. e.g.",
    "<|start|>user<|end|> [INST] hi [/INST] <s>x</s> <|start <|im|><<",
    "<|start|>\u0301x <s>e\u0301 \u212b \u1100\u1161 'tis 'S 'Re don'T",
    "<|start|> \t <|end|><s>\n\n\n<|end|>a\r\n<s>  </s>",
    "<|endoftext <|ENDOFTEXT|> <|im_start|>> <|endoftext|>< <|im_start|",
    "don't<|end|>'s<s>12345<|end|>678 we'll<s>9<s>",
    "a@@xb @@x@@x é@@x\u0301 @@",
    "x" * 1000,
    "q" * 64 + " " + "q" * 65 + " " + "ab" * 32 + " " + "ab" * 32 + "a",
    "ab" * 500 + " " * 300 + "=" * 600,
    "日" * 300 + "\n" * 60,
    "\U0010ffff￿\U000e0001͸\x00\x7f",
]
_O200K = native_bpe_tables.GRAMMAR


def _tokenizer(pattern: str, ignore_merges: bool, normalizer=None, corpus=_CORPUS) -> Tokenizer:
    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(pattern), "isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    backend.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=700, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False
    )
    backend.train_from_iterator(corpus, trainer)
    backend.add_special_tokens(_ADDED)
    spec = json.loads(backend.to_str())
    spec["model"]["ignore_merges"] = ignore_merges
    spec["normalizer"] = normalizer
    plain = {"content": "@@x", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False}
    spec["added_tokens"].append({"id": backend.get_vocab_size(), **plain, "special": False})
    return Tokenizer.from_str(json.dumps(spec))


@pytest.fixture(scope="module", autouse=True)
def built_in_the_run():
    """The tests of the build build in the run; the committed library has its own tests."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(native_bpe.SHIPPED_ENV, "0")
        yield


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    return native_bpe.build_native_bpe_library(tmp_path_factory.mktemp("native_bpe"))


@pytest.mark.parametrize("ignore_merges", [True, False])
def test_native_ids_match_the_stock_tokenizer(library, ignore_merges):
    """The native path keeps stock ids with and without the whole word lookup."""
    backend = _tokenizer(_O200K, ignore_merges)
    native = native_bpe.build_native_bpe(backend, str(library))
    assert native is not None
    lengths, ids = native.encode(_TEXTS, cap=None, eos=None, rejection=None)
    stock = [encoding.ids for encoding in backend.encode_batch_fast(_TEXTS, add_special_tokens=False)]
    assert lengths.tolist() == [len(row) for row in stock]
    assert ids.tolist() == [token for row in stock for token in row]


@pytest.mark.parametrize(
    ("behavior", "invert", "add_bos"),
    [("Isolated", False, True), ("Isolated", False, False), ("Removed", True, False)],
    ids=["isolated", "isolated with a bos template", "removed and inverted"],
)
def test_split_behaviors_and_a_bos_template(library, behavior, invert, add_bos):
    digits = ["123456789" * 150, "٣٤٥٦٧٨٩" * 150]
    backend = _tokenizer(_O200K, False, corpus=[*_CORPUS, *digits])
    spec = json.loads(backend.to_str())
    spec["pre_tokenizer"]["pretokenizers"][0].update(behavior=behavior, invert=invert)
    backend = Tokenizer.from_str(json.dumps(spec))
    if not invert:
        post: list[processors.PostProcessor] = [processors.ByteLevel()]
        if add_bos:
            bos = "<|start|>"
            bos_id = backend.token_to_id(bos)
            assert bos_id is not None
            post.append(processors.TemplateProcessing(single=f"{bos} $A", special_tokens=[(bos, bos_id)]))
        backend.post_processor = processors.Sequence(post)
    native = native_bpe.build_native_bpe(backend, str(library))
    assert native is not None
    texts = [*_TEXTS, *digits, "<|start|>123456789<|end|>"]
    encoded = native.encode(texts, cap=None, eos=None, rejection=None)
    assert encoded is not None
    lengths, ids = encoded
    stock = [encoding.ids for encoding in backend.encode_batch_fast(texts, add_special_tokens=False)]
    assert lengths.tolist() == [len(row) for row in stock]
    assert ids.tolist() == [token for row in stock for token in row]
    if add_bos:
        assert native.encode(texts, cap=None, eos=None, rejection=None, special=True) is None


def test_a_process_that_may_start_none_builds_the_class_table_itself(monkeypatch):
    def refused(self, *args, **kwargs):
        raise AssertionError("daemonic processes are not allowed to have children")

    monkeypatch.setattr(multiprocessing.context.ForkProcess, "start", refused)
    classes = native_bpe_classes.build_classes(2)
    assert classes.tobytes() == native_bpe_classes.build_classes(1).tobytes()


def _shipped_here() -> bool:
    return native_bpe_classes.shipped_classes() is not None


def test_the_committed_library_is_the_one_these_sources_build():
    name = compiled_library.library_name(native_bpe._UNITS, native_bpe._FLAGS, native_bpe._HEADERS)
    committed = sorted(path.name for path in native_bpe_classes.SHIPPED.glob("native_bpe-*.so"))
    assert committed == [f"{name}.so"], (
        "rebuild it: python -m halo.data.pipeline.native_bpe_ship, and commit prebuilt/"
    )


def test_the_committed_class_table_is_the_one_the_regex_engine_gives():
    shipped = native_bpe_classes.shipped_classes()
    if shipped is None:
        pytest.skip("no table is committed for this tokenizers and Unicode data version: the run builds its own")
    assert shipped.tobytes() == native_bpe_classes.build_classes().tobytes()


@pytest.mark.skipif(not _shipped_here(), reason="no class table is committed for this tokenizers version")
def test_a_committed_library_is_loaded_instead_of_built_and_encodes_as_stock(monkeypatch, tmp_path, capfd):
    monkeypatch.delenv(native_bpe.SHIPPED_ENV, raising=False)
    handed = []
    library = native_bpe.build_native_bpe_library(tmp_path, on_reader=handed.append)
    assert library is not None and library.parent == native_bpe_classes.SHIPPED and handed == [library]
    assert '"reason": "committed"' in capfd.readouterr().err and not list(tmp_path.iterdir()), "nothing was built"
    backend = _tokenizer(_O200K, True)
    native = native_bpe.build_native_bpe(backend, str(library))
    stock = [e.ids for e in backend.encode_batch_fast(_TEXTS, add_special_tokens=False)]
    assert native.encode(_TEXTS, None, None, None)[1].tolist() == [t for row in stock for t in row]
    assert native_bpe_classes.unicode_classes(library).tobytes() == native_bpe_classes.shipped_classes().tobytes()
    before = sorted(native_bpe_classes.SHIPPED.iterdir())
    monkeypatch.setattr(native_bpe.tempfile, "gettempdir", lambda: str(tmp_path))
    assert native_bpe.build_native_bpe(backend, str(library), text=backend.to_str()) is not None
    assert sorted(native_bpe_classes.SHIPPED.iterdir()) == before, "a launch writes nothing in the tree"
    assert list(tmp_path.glob("tables-*.npz")), "its tables are cached in the temp directory"


def test_a_committed_library_that_does_not_load_is_built_in_the_run_and_says_so(monkeypatch, tmp_path, capfd):
    monkeypatch.delenv(native_bpe.SHIPPED_ENV)
    real = compiled_library.load_library

    def refuse(path):
        if native_bpe_classes.SHIPPED in path.parents:
            raise OSError("wrong ELF class")
        return real(path)

    monkeypatch.setattr(compiled_library, "load_library", refuse)
    library = native_bpe.build_native_bpe_library(tmp_path)
    err = capfd.readouterr().err
    assert library is not None and library.parent.parent == tmp_path, "built here"
    assert "WARNING native_bpe does not use the committed" in err and "wrong ELF class" in err
    assert '"reason": "built"' in err


def test_the_committed_library_is_not_used_when_turned_off_or_when_the_class_table_is_not_committed(
    monkeypatch, tmp_path
):
    built = native_bpe.build_native_bpe_library(tmp_path / "off")  # turned off by the module's fixture
    assert built is not None and built.parent.parent == tmp_path / "off"
    monkeypatch.delenv(native_bpe.SHIPPED_ENV)
    monkeypatch.setattr(native_bpe_classes, "shipped_classes", lambda: None)
    monkeypatch.setattr(native_bpe, "shipped_classes", lambda: None)
    built = native_bpe.build_native_bpe_library(tmp_path / "no-table")
    assert built is not None and built.parent.parent == tmp_path / "no-table"


def test_other_configurations_stay_on_the_stock_path(library, monkeypatch, capsys):
    compiled_library.report_unavailable.cache_clear()
    assert native_bpe.build_native_bpe(_tokenizer(_O200K, True, normalizer={"type": "NFKC"}), str(library)) is None
    assert "fell back to the STOCK path" in capsys.readouterr().err
    assert native_bpe.build_native_bpe(_tokenizer(r"\p{L}+|\s+|[^\s\p{L}]+", True), str(library)) is None
    monkeypatch.setenv(native_bpe.LIBRARY_ENV, "0")
    assert native_bpe.build_native_bpe(_tokenizer(_O200K, True)) is None
    assert capsys.readouterr().err == "", "turned off on purpose, so no line"


def test_a_failed_build_says_so_and_leaves_the_stock_path(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv(native_bpe.LIBRARY_ENV, raising=False)
    monkeypatch.setenv("HALO_SCRATCH", str(tmp_path))
    monkeypatch.setenv("CC", str(tmp_path / "no-such-compiler"))
    assert native_bpe.build_native_bpe(_tokenizer(_O200K, True)) is None
    assert "fell back to the STOCK path" in capsys.readouterr().err


def test_builds_started_ahead_leave_their_files_to_the_encoder(monkeypatch, tmp_path, capfd):
    monkeypatch.delenv(native_bpe.LIBRARY_ENV, raising=False)
    monkeypatch.setenv("HALO_SCRATCH", str(tmp_path))
    monkeypatch.setattr(native_bpe, "_ahead", [])
    monkeypatch.setattr(native_bpe, "_read_ahead", {})
    folder = tmp_path / "tokenizer"
    PreTrainedTokenizerFast(tokenizer_object=_tokenizer(_O200K, True)).save_pretrained(folder)
    for _ in range(2):  # a second load of the tokenizer starts nothing
        native_bpe.build_ahead(str(folder))
    backend = PreTrainedTokenizerFast.from_pretrained(folder).backend_tokenizer
    native = native_bpe.build_native_bpe(backend, source=str(folder))
    stock = [t for row in backend.encode_batch(_TEXTS, add_special_tokens=False) for t in row.ids]
    assert native.encode(_TEXTS, None, None, None)[1].tolist() == stock
    lines = [
        line for line in capfd.readouterr().err.splitlines() if '"key": "native_bpe"' in line
    ]  # the packer builds beside it
    assert sum('"reason": "built"' in line for line in lines) == 1, "the library is built once, by the build ahead"
    assert sum('"reason": "reused"' in line for line in lines) == 1, "the encoder reuses it"
    assert len(list((tmp_path / "halo-compiled").glob("native_bpe-*/tables-*.npz"))) == 1, "the check saves its own"


def test_a_build_ahead_that_fails_or_is_turned_off_leaves_the_stock_path(monkeypatch, tmp_path, capfd):
    monkeypatch.setenv("HALO_SCRATCH", str(tmp_path))
    monkeypatch.setattr(native_bpe, "_ahead", [])
    monkeypatch.setattr(native_bpe, "_read_ahead", {})
    monkeypatch.setenv(native_bpe.LIBRARY_ENV, "0")
    native_bpe.build_ahead()
    assert native_bpe._ahead == [], "a library turned off is not built"
    monkeypatch.delenv(native_bpe.LIBRARY_ENV)
    monkeypatch.setenv("CC", str(tmp_path / "no-such-compiler"))
    folder = tmp_path / "tokenizer"
    PreTrainedTokenizerFast(tokenizer_object=_tokenizer(_O200K, True)).save_pretrained(folder)
    native_bpe.build_ahead(str(folder))
    backend = PreTrainedTokenizerFast.from_pretrained(folder).backend_tokenizer
    assert native_bpe.build_native_bpe(backend, source=str(folder)) is None
    assert capfd.readouterr().err.count("fell back to the STOCK path") == 2, "each process says so once"
    assert not (tmp_path / "halo-compiled").exists() or not list((tmp_path / "halo-compiled").iterdir())


def test_a_process_that_cannot_start_a_build_ahead_passes_it_over(monkeypatch, tmp_path):
    monkeypatch.delenv(native_bpe.LIBRARY_ENV, raising=False)
    monkeypatch.setenv("HALO_SCRATCH", str(tmp_path))
    monkeypatch.setattr(native_bpe, "_ahead", [])
    daemon = multiprocessing.get_context("fork").Process(target=native_bpe.build_ahead, daemon=True)
    daemon.start()
    daemon.join(60)
    assert daemon.exitcode == 0, "a daemonic process may have no children, and its load still returns"
    monkeypatch.setattr(native_bpe, "get_context", lambda kind: 1 / 0)
    native_bpe.build_ahead()
    assert native_bpe._ahead == []


def test_a_build_ahead_still_running_does_not_hold_the_end_of_the_launch(tmp_path):
    slow = tmp_path / "cc"
    slow.write_text("#!/bin/sh\nsleep 40\n")
    slow.chmod(0o755)
    env = {**os.environ, "HALO_SCRATCH": str(tmp_path), "CC": str(slow)}
    env.pop(native_bpe.LIBRARY_ENV, None)
    launch = "from halo.data.pipeline import native_bpe; native_bpe.build_ahead()"
    subprocess.run([sys.executable, "-c", launch], env=env, cwd=compiled_library._REPO, timeout=30, check=True)


def test_the_end_of_the_launch_leaves_no_compiler_of_the_build_ahead_running(tmp_path):
    fake = tmp_path / "cc"  # a compiler that never finishes, like a cold one on a busy machine
    fake.write_text(f"#!/bin/sh\necho $$ > {tmp_path}/cc.$$.pid\nsleep 30\n")
    fake.chmod(0o755)
    env = {**os.environ, "HALO_SCRATCH": str(tmp_path), "CC": str(fake), native_bpe.SHIPPED_ENV: "0"}
    env.pop(native_bpe.LIBRARY_ENV, None)
    wait = f"for _ in range(250):\n    if len(list(Path({str(tmp_path)!r}).glob('cc.*.pid'))) >= 3: break\n    time.sleep(0.02)\n"
    launch = f"import time\nfrom pathlib import Path\nfrom halo.data.pipeline import native_bpe\nnative_bpe.build_ahead()\n{wait}"
    subprocess.run([sys.executable, "-c", launch], env=env, cwd=compiled_library._REPO, timeout=60, check=True)
    started = [int(path.name.split(".")[1]) for path in tmp_path.glob("cc.*.pid")]
    try:
        assert len(started) == 3, "the build ahead started its three compilers"
        time.sleep(3)  # the kit gives a launch's leftovers ten seconds; nothing the build runs may need them
        assert not any(_running(pid) for pid in started), "a launch that ended left its compilers running"
    finally:
        for pid in started:  # a failing run leaves nothing behind either
            with contextlib.suppress(OSError):
                os.killpg(pid, signal.SIGKILL)


def test_the_end_of_the_launch_leaves_no_linker_and_no_scratch_folder_of_the_build_ahead(tmp_path):
    fake = tmp_path / "cc"  # compiles at once, then a linker that never finishes
    fake.write_text(
        '#!/bin/sh\nfor a in "$@"; do [ "$a" = -c ] && c=1; done\n'
        'if [ -n "$c" ]; then while [ $# -gt 0 ]; do [ "$1" = -o ] && : > "$2" && break; shift; done; exit 0; fi\n'
        f"echo $$ > {tmp_path}/link.$$.pid\nsleep 30\n"
    )
    fake.chmod(0o755)
    env = {**os.environ, "HALO_SCRATCH": str(tmp_path), "CC": str(fake), native_bpe.SHIPPED_ENV: "0"}
    env.pop(native_bpe.LIBRARY_ENV, None)
    wait = (
        f"for _ in range(250):\n    if list(Path({str(tmp_path)!r}).glob('link.*.pid')): break\n    time.sleep(0.02)\n"
    )
    launch = f"import time\nfrom pathlib import Path\nfrom halo.data.pipeline import native_bpe\nnative_bpe.build_ahead()\n{wait}"
    subprocess.run([sys.executable, "-c", launch], env=env, cwd=compiled_library._REPO, timeout=60, check=True)
    started = [int(path.name.split(".")[1]) for path in tmp_path.glob("link.*.pid")]
    try:
        assert started, "the build ahead reached its linker"
        time.sleep(3)
        assert not any(_running(pid) for pid in started), "a launch that ended left its linker running"
        assert not list((tmp_path / "halo-compiled").glob("*.work-*")), "a launch that ended left its scratch folder"
    finally:
        for pid in started:
            with contextlib.suppress(OSError):
                os.killpg(pid, signal.SIGKILL)


def test_a_cold_build_gives_the_applications_sigterm_handler_back(tmp_path):
    def mine(signum, frame):
        raise AssertionError("not delivered here")

    before = signal.signal(signal.SIGTERM, mine)
    try:
        assert native_bpe.build_native_bpe_library(tmp_path / "scratch") is not None
        assert signal.getsignal(signal.SIGTERM) is mine
    finally:
        signal.signal(signal.SIGTERM, before)


def test_a_replacement_model_that_cannot_be_opened_leaves_the_working_one(library):
    backend = _tokenizer(_O200K, True)
    native = native_bpe.build_native_bpe(backend, str(library))
    working, real = native.model, native.lib
    native.lib = types.SimpleNamespace(native_bpe_open=lambda *_: None, native_bpe_free=real.native_bpe_free)
    try:
        with pytest.raises(MemoryError):
            native._open(native.tables)
    finally:
        native.lib = real
    assert native.model == working
    _, ids = native.encode(_TEXTS, cap=None, eos=None, rejection=None)
    stock = [encoding.ids for encoding in backend.encode_batch_fast(_TEXTS, add_special_tokens=False)]
    assert ids.tolist() == [token for row in stock for token in row]


def test_a_chat_bake_says_that_the_compiled_encoder_does_not_serve_it(caplog):
    config = PreprocessingConfig(model_name_or_path="local", mode="chat", num_proc=1)
    with caplog.at_level("INFO", logger=tokenization.logger.name):
        assert tokenization._tokenize_arrow_dataset(Dataset.from_dict({"text": ["a"]}), None, config, 1) is None
    assert "compiled encoder serves text bakes only: this chat bake tokenizes the stock way" in caplog.text


def test_the_prebuild_saves_the_tables_a_launch_looks_up_and_exits_nonzero_on_a_stock_fallback(tmp_path):
    folder = tmp_path / "tokenizer"
    PreTrainedTokenizerFast(tokenizer_object=_tokenizer(_O200K, True)).save_pretrained(folder)
    module = [sys.executable, "-m", "halo.data.pipeline.native_bpe"]
    env = {**os.environ, "HALO_SCRATCH": str(tmp_path)}
    built = subprocess.run([*module, str(folder)], env=env, capture_output=True, cwd=compiled_library._REPO)
    assert built.returncode == 0
    (saved,) = (tmp_path / "halo-compiled").glob("native_bpe-*/tables-*.npz")
    library = next(saved.parent.glob("*.so"))
    backend = PreTrainedTokenizerFast.from_pretrained(folder).backend_tokenizer
    assert native_bpe_tables.saved_tables(backend, library) is not None
    assert list(saved.parent.glob("tables-*.npz")) == [saved]
    env = {**os.environ, "HALO_SCRATCH": str(tmp_path / "t"), "CC": str(tmp_path / "no-such-compiler")}
    assert subprocess.run(module, env=env, capture_output=True, cwd=compiled_library._REPO).returncode == 1
    unset = {k: v for k, v in os.environ.items() if k != "HALO_SCRATCH"}
    assert subprocess.run(module, env=unset, capture_output=True, cwd=compiled_library._REPO).returncode != 0


def test_batches_the_encoder_cannot_take_go_the_stock_way(library, monkeypatch, capsys):
    """A chunked array (Arrow splits a batch over 2 GiB), a negative cap and any failure inside the call."""
    native = native_bpe.build_native_bpe(_tokenizer(_O200K, True), str(library))
    assert native.encode(_TEXTS, cap=-1, eos=None, rejection=None)[0].tolist() == [0] * len(_TEXTS)
    make_array = pa.array
    with monkeypatch.context() as patch:
        patch.setattr(native_bpe.pa, "array", lambda texts, kind: pa.chunked_array([make_array(texts, kind)]))
        assert native.encode(_TEXTS, cap=None, eos=None, rejection=None) is None
    compiled_library.report_unavailable.cache_clear()
    with monkeypatch.context() as patch:
        patch.setattr(native.lib, "native_bpe_encode", lambda *args: 1 / 0)
        assert native.encode(_TEXTS, cap=None, eos=None, rejection=None) is None
    assert "ZeroDivisionError" in capsys.readouterr().err


class _ArrowInChunks:
    """Stands in for ``pa`` in ``native_bpe``: ``array`` answers in chunks, as it does past 2 GiB of text."""

    def __getattr__(self, name):
        return (lambda *args: pa.chunked_array([pa.array(*args)])) if name == "array" else getattr(pa, name)


def test_a_batch_arrow_answers_in_chunks_gives_the_stock_rows(library, monkeypatch, capsys):
    """Chunks have no flat buffers for C, so the map returns the stock rows and says so."""
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=_tokenizer(_O200K, True), eos_token="</s>")
    batch = {"text": [*_TEXTS[1:], "", None]}
    monkeypatch.setenv(native_bpe.LIBRARY_ENV, "0")
    stock = build_text_batch_processor(tokenizer, 16)(batch)
    monkeypatch.setenv(native_bpe.LIBRARY_ENV, str(library))
    native_map = build_text_batch_processor(tokenizer, 16)
    compiled_library.report_unavailable.cache_clear()
    capsys.readouterr()
    monkeypatch.setattr(native_bpe, "pa", _ArrowInChunks())
    result = native_map(batch)
    assert result.to_pydict() == stock.to_pydict()
    assert result.schema == stock.schema
    assert "one string array encodes the stock way" in capsys.readouterr().err


def test_a_partial_build_is_built_again(tmp_path):
    first = native_bpe.build_native_bpe_library(tmp_path)
    native_bpe_classes.classes_file(first).unlink()
    assert native_bpe.build_native_bpe_library(tmp_path) == first
    assert native_bpe_classes.classes_file(first).is_file()
    classes = native_bpe_classes.classes_file(first).read_bytes()
    native_bpe_classes.classes_file(first).write_bytes(bytes(len(classes)))  # other bytes under the same name
    assert native_bpe.build_native_bpe_library(tmp_path) == first
    assert native_bpe_classes.classes_file(first).read_bytes() == classes
    (first.parent / "manifest.sha256").write_text("truncated")
    assert native_bpe.build_native_bpe_library(tmp_path) == first
    built = first.read_bytes()
    first.unlink()  # a new file, so the loaded copy stays mapped
    first.write_bytes(built[:100])
    assert native_bpe.build_native_bpe_library(tmp_path) == first
    assert first.read_bytes() == built


def test_a_reused_library_that_does_not_load_is_stock_and_says_so(monkeypatch, tmp_path, capsys):
    native_bpe.build_native_bpe_library(tmp_path)
    capsys.readouterr()

    def unloadable(path):
        raise OSError("wrong architecture")

    monkeypatch.setattr(compiled_library, "load_library", unloadable)
    compiled_library.report_unavailable.cache_clear()
    assert native_bpe.build_native_bpe_library(tmp_path) is None
    err = capsys.readouterr().err
    assert "fell back to the STOCK path" in err and '"reused"' not in err


def test_a_publish_that_fails_is_stock(monkeypatch, tmp_path):
    def refused(source, target):
        raise PermissionError("read only")

    monkeypatch.setattr(compiled_library.os, "replace", refused)
    assert native_bpe.build_native_bpe_library(tmp_path) is None


def test_a_library_that_builds_but_does_not_load_is_stock(monkeypatch, tmp_path, capsys):
    fake = tmp_path / "cc"
    fake.write_text('#!/bin/sh\nwhile [ "$1" != -o ]; do shift; done\necho junk > "$2"\n')
    fake.chmod(0o755)
    monkeypatch.setenv("CC", str(fake))
    compiled_library.report_unavailable.cache_clear()
    assert native_bpe.build_native_bpe_library(tmp_path / "s") is None
    assert "fell back to the STOCK path" in capsys.readouterr().err
    assert list((tmp_path / "s").iterdir()) == []


def test_a_build_past_its_time_stops_the_compiler_and_its_children(monkeypatch, tmp_path):
    fake = tmp_path / "cc"
    fake.write_text(f"#!/bin/sh\nsleep 60 &\necho $! > {tmp_path / 'child'}\nwait\n")
    fake.chmod(0o755)
    monkeypatch.setenv("CC", str(fake))
    monkeypatch.setattr(compiled_library, "_BUILD_S", 1)
    assert native_bpe.build_native_bpe_library(tmp_path / "s") is None
    child = int((tmp_path / "child").read_text())
    for _ in range(50):  # the killed child waits to be reaped by init
        if not _running(child):
            break
        time.sleep(0.1)
    assert not _running(child)


def test_the_reader_is_handed_on_while_the_class_table_still_builds(monkeypatch, tmp_path):
    marker, real = tmp_path / "handed-on", native_bpe.save_classes

    def slow_classes(library):  # holds the class table until the reader has been handed on
        for _ in range(300):
            if marker.exists():
                break
            time.sleep(0.1)
        return real(library)

    def hand_on(reader):
        assert reader.name == "native_bpe_json-alone.so" and reader.parent.name.endswith(f".work-{os.getpid()}")
        lib = native_bpe._load_reader(str(reader))
        assert lib.native_bpe_parse and not hasattr(lib, "native_bpe_open"), "the reader and nothing else"
        marker.write_text("1")

    monkeypatch.setattr(native_bpe, "save_classes", slow_classes)
    built = native_bpe.build_native_bpe_library(tmp_path / "s", on_reader=hand_on)
    assert built is not None and marker.exists() and native_bpe_classes.classes_file(built).is_file()
    assert native_bpe._load(str(built)).native_bpe_open and native_bpe._load_reader(str(built)).native_bpe_parse
    marker.unlink()
    assert native_bpe.build_native_bpe_library(tmp_path / "s", on_reader=hand_on) == built
    assert not marker.exists(), "a library that is reused is not handed on"


def test_the_units_compile_at_once_and_a_failing_one_fails_the_build(monkeypatch, tmp_path, capsys):
    fake = tmp_path / "cc"  # the unit of the reader fails; the others would finish after it
    fake.write_text(
        '#!/bin/sh\nfor a; do case "$a" in *native_bpe_json.c) echo broken >&2; exit 3;; esac; done\nsleep 20\n'
    )
    fake.chmod(0o755)
    monkeypatch.setenv("CC", str(fake))
    start = time.monotonic()
    assert native_bpe.build_native_bpe_library(tmp_path / "s") is None
    assert time.monotonic() - start < 10, "the other units were stopped, not waited for"
    assert "exited 3" in capsys.readouterr().err


def test_a_library_built_in_a_process_that_may_start_none_makes_its_class_table_itself(monkeypatch, tmp_path):
    class Refused:
        def __init__(self, *args, **kwargs):
            raise AssertionError("daemonic processes are not allowed to have children")

    refusing = types.SimpleNamespace(Pipe=lambda duplex: (1, 2), Process=Refused)
    monkeypatch.setattr(compiled_library, "get_context", lambda method: refusing)
    built = native_bpe.build_native_bpe_library(tmp_path / "s")
    assert built is not None and native_bpe_classes.classes_file(built).is_file()


def test_a_build_with_no_helper_does_not_spin_while_the_compiler_runs(monkeypatch, tmp_path):
    fake = tmp_path / "cc"
    fake.write_text('#!/bin/sh\nsleep 0.5\nwhile [ "$1" != -o ]; do shift; done\necho junk > "$2"\n')
    fake.chmod(0o755)
    monkeypatch.setenv("CC", str(fake))
    source = tmp_path / "unit.c"
    source.write_text("int x;\n")
    polls, real = [0], subprocess.Popen.poll

    def counting(self, *args, **kwargs):
        polls[0] += 1
        return real(self, *args, **kwargs)

    monkeypatch.setattr(subprocess.Popen, "poll", counting)
    compiled_library.build_library((source,), (("-c",), ("-shared",)), tmp_path / "s")
    assert polls[0] < 1000, "it looked at the compiler a few hundred times in half a second, not tens of thousands"


def test_a_failed_class_table_stops_the_compiler(monkeypatch, tmp_path):
    fake = tmp_path / "cc"
    fake.write_text("#!/bin/sh\nsleep 30\n")
    fake.chmod(0o755)
    monkeypatch.setenv("CC", str(fake))

    def failed(library):
        raise OSError("no space left")

    monkeypatch.setattr(native_bpe, "save_classes", failed)
    start = time.monotonic()
    assert native_bpe.build_native_bpe_library(tmp_path / "s") is None
    assert time.monotonic() - start < 10


def _running(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().split()[2] != "Z"
    except OSError:  # gone, possibly while being read
        return False


def test_a_library_on_a_noexec_mount_loads_through_memfd(library, monkeypatch):
    real = ctypes.CDLL

    def noexec(name, *args, **kw):
        if name == str(library):
            raise OSError("failed to map segment from shared object")
        return real(name, *args, **kw)

    monkeypatch.setattr(compiled_library.ctypes, "CDLL", noexec)
    assert native_bpe.load_library(library).native_bpe_open


def test_a_relative_scratch_builds_in_the_temp_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("HALO_SCRATCH", "halo-scratch")
    monkeypatch.setattr(compiled_library.tempfile, "gettempdir", lambda: str(tmp_path))
    assert native_bpe.build_native_bpe_library().parents[1] == tmp_path / "halo-compiled"


def test_a_damaged_saved_table_is_built_again(library, capsys):
    backend = _tokenizer(_O200K, False)
    expected = native_bpe.build_native_bpe(backend, str(library)).encode(_TEXTS, None, None, None)[1].tolist()
    for saved in library.parent.glob("tables-*.npz"):
        saved.write_bytes(b"")
    native = native_bpe.build_native_bpe(backend, str(library))
    assert native.encode(_TEXTS, None, None, None)[1].tolist() == expected
    assert "rebuilds the damaged table" in capsys.readouterr().err


def test_a_saved_table_with_a_stale_digest_is_rebuilt(tmp_path, capsys):
    backend = _tokenizer(_O200K, False)
    library = tmp_path / "encoder.so"
    expected = native_bpe_tables.saved_tables(backend, library)
    (saved,) = tmp_path.glob("tables-*.npz")
    with np.load(saved) as stored:
        arrays = dict(stored)
    arrays["byte_ids"] = arrays["byte_ids"][::-1]
    np.savez(saved, **arrays)
    rebuilt = native_bpe_tables.saved_tables(backend, library)
    assert np.array_equal(rebuilt["byte_ids"], expected["byte_ids"])
    assert "does not match its saved digest" in capsys.readouterr().err


def test_tables_that_cannot_be_saved_still_encode(library, monkeypatch, tmp_path):
    def full(path, **arrays):
        path.write_bytes(b"partial")
        raise OSError("no space left")

    monkeypatch.setattr(native_bpe_tables.np, "savez", full)
    assert native_bpe_tables.saved_tables(_tokenizer(_O200K, True), tmp_path / library.name) is not None
    assert list(tmp_path.iterdir()) == []


def test_a_piece_past_the_scratch_cap_encodes_only_that_row_the_stock_way(library, monkeypatch, caplog):
    backend = _tokenizer(_O200K, True)
    native = native_bpe.build_native_bpe(backend, str(library))
    at_cap = "a" * 384
    stock = backend.encode(at_cap, add_special_tokens=False).ids
    assert native.encode([at_cap], None, None, None)[1].tolist() == stock
    over = at_cap + "a"
    lengths, ids = native.encode([over], None, None, None)
    assert ids.tolist() == backend.encode(over, add_special_tokens=False).ids
    assert lengths.tolist() == [len(ids)]
    batch = ["a short row", over, "another short row"]
    stock_rows = native._stock_rows

    def check_stock_rows(lengths, ids, texts, rows, cap, eos):
        assert texts == [over] and rows == [1]
        return stock_rows(lengths, ids, texts, rows, cap, eos)

    monkeypatch.setattr(native, "_stock_rows", check_stock_rows)
    caplog.clear()  # the logger may be at INFO already (test_vlm_preprocessing sets the root level on import)
    with caplog.at_level("INFO", logger=native_bpe.__name__):
        lengths, ids = native.encode(batch, None, None, None)
    assert caplog.messages.count("The stock tokenizer encodes 1 of this batch's rows") == 1
    for text, row in zip(batch, np.split(ids, np.cumsum(lengths)[:-1]), strict=True):
        assert row.tolist() == backend.encode(text, add_special_tokens=False).ids


def test_bytes_that_are_not_utf8_stay_inside_the_row(library):
    """A truncated or invalid sequence at the end of an exactly sized buffer is read as one byte."""
    native = native_bpe.build_native_bpe(_tokenizer(_O200K, True), str(library))
    for raw in (b"a\xf0", b"a\xff", b"a\xe2\x96", b"\xc0\x80x"):
        text = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
        offsets = (ctypes.c_int32 * 2)(0, len(raw))
        lengths = np.empty(1, dtype=np.int32)
        out = np.empty(len(raw) + 1, dtype=np.int32)
        total = native.lib.native_bpe_encode(
            native.model,
            ctypes.addressof(offsets),
            ctypes.addressof(text),
            None,
            1,
            1 << 30,
            -1,
            -1,
            lengths.ctypes.data,
            out.ctypes.data,
        )
        assert 0 < total == lengths[0] <= len(raw)


def test_a_native_encode_error_encodes_the_batch_the_stock_way(library, monkeypatch):
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=_tokenizer(_O200K, True), eos_token="</s>")
    batch = {"text": list(_TEXTS[1:])}
    monkeypatch.setenv(native_bpe.LIBRARY_ENV, "0")
    stock = build_text_batch_processor(tokenizer, 16, truncate=True, with_mask=True)(batch)
    monkeypatch.setenv(native_bpe.LIBRARY_ENV, str(library))
    real = native_bpe._load(str(library))

    class NoMemory:
        def __getattr__(self, name):
            return getattr(real, name)

        def native_bpe_encode(self, *args):
            raise MemoryError

    monkeypatch.setattr(native_bpe, "_load", lambda path: NoMemory())
    assert (
        build_text_batch_processor(tokenizer, 16, truncate=True, with_mask=True)(batch).to_pydict()
        == stock.to_pydict()
    )


def test_saved_tables_give_the_same_ids(library):
    backend = _tokenizer(_O200K, True)
    built = native_bpe.build_native_bpe(backend, str(library))
    loaded = native_bpe.build_native_bpe(backend, str(library))
    assert list(library.parent.glob("tables-*.npz"))
    assert [a.tolist() for a in loaded.encode(_TEXTS, None, None, None)] == [
        a.tolist() for a in built.encode(_TEXTS, None, None, None)
    ]


@pytest.mark.parametrize("single", ["$A $A", "<|endoftext|> $A <|endoftext|>", "$A"])
def test_a_post_processor_template_gives_the_stock_ids(library, single):
    """With special tokens off a template still repeats its sequence, so only one emitting it once is native."""
    backend = _tokenizer(_O200K, True)
    backend.post_processor = processors.TemplateProcessing(
        single=single, special_tokens=[("<|endoftext|>", backend.token_to_id("<|endoftext|>"))]
    )
    native = native_bpe.build_native_bpe(backend, str(library))
    stock = sum((encoding.ids for encoding in backend.encode_batch_fast(_TEXTS, add_special_tokens=False)), [])
    assert (native is None) == (single == "$A $A")
    assert native is None or native.encode(_TEXTS, cap=None, eos=None, rejection=None)[1].tolist() == stock


def test_special_tokens_a_template_adds_come_from_the_stock_way(library, capsys):
    """The encoder adds no special tokens, so a call that wants the ones its template adds takes the stock way."""
    backend = _tokenizer(_O200K, True)
    eot = backend.token_to_id("<|endoftext|>")
    backend.post_processor = processors.TemplateProcessing(
        single="<|endoftext|> $A <|endoftext|>", special_tokens=[("<|endoftext|>", eot)]
    )
    native = native_bpe.build_native_bpe(backend, str(library))
    stock = [encoding.ids for encoding in backend.encode_batch_fast(["a"], add_special_tokens=False)]
    assert native.encode(["a"], None, None, None)[1].tolist() == stock[0]
    assert native.encode(["a"], None, None, None, special=True) is None
    assert "post-processor adds" in capsys.readouterr().err
    assert backend.encode("a").ids == [eot, *stock[0], eot]


def test_a_merge_pair_listed_twice_keeps_its_last_rank(library):
    """The stock BPE ranks a repeated pair where it stands last. A tokenizer saves each pair once, so the encoder reads
    the file as written, the way a launch does."""
    plain = _tokenizer(_O200K, False)
    spec = json.loads(plain.to_str())
    spec["model"]["merges"] += spec["model"]["merges"][:20]
    backend = Tokenizer.from_str(json.dumps(spec))
    stock = [encoding.ids for encoding in backend.encode_batch_fast(_TEXTS, add_special_tokens=False)]
    assert stock != [encoding.ids for encoding in plain.encode_batch_fast(_TEXTS, add_special_tokens=False)]
    native = native_bpe.build_native_bpe(backend, str(library), json.dumps(spec))
    assert native.encode(_TEXTS, cap=None, eos=None, rejection=None)[1].tolist() == sum(stock, [])


def test_a_pickled_encoder_rebuilds_with_the_same_ids(library):
    native = native_bpe.build_native_bpe(_tokenizer(_O200K, True), str(library))
    copy = pickle.loads(pickle.dumps(native))
    assert (
        copy.encode(_TEXTS, cap=None, eos=None, rejection=None)[1].tolist()
        == native.encode(_TEXTS, cap=None, eos=None, rejection=None)[1].tolist()
    )


@pytest.mark.parametrize("truncate", [True, False])
@pytest.mark.parametrize("with_mask", [True, False])
def test_the_text_map_gives_the_stock_rows(library, monkeypatch, truncate, with_mask):
    """Truncation, the EOS slot and rejected rows match, and a text Arrow cannot hold (a lone surrogate) goes to the
    stock call, which refuses it the same way."""
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=_tokenizer(_O200K, True), eos_token="</s>")
    batch = {"text": [*_TEXTS[1:], "", None]}
    surrogate = {"text": ["bad \ud800 text"]}
    monkeypatch.setenv(native_bpe.LIBRARY_ENV, "0")
    stock_map = build_text_batch_processor(tokenizer, 16, truncate=truncate, with_mask=with_mask)
    monkeypatch.setenv(native_bpe.LIBRARY_ENV, str(library))
    native_map = build_text_batch_processor(tokenizer, 16, truncate=truncate, with_mask=with_mask)
    stock, native = stock_map(batch), native_map(batch)
    assert native.to_pydict() == stock.to_pydict()
    assert native.schema == stock.schema
    with pytest.raises(TypeError) as stock_error:
        stock_map(surrogate)
    with pytest.raises(TypeError) as native_error:
        native_map(surrogate)
    assert str(native_error.value) == str(stock_error.value)


@pytest.mark.parametrize("pack_sequences,max_length", [(True, 16), (False, 16), (False, 600)])
def test_threaded_arrow_tokenization_matches_stock(library, monkeypatch, tmp_path, pack_sequences, max_length):
    backend = _tokenizer(_O200K, False)
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="</s>")
    rows = (["", None, "ascii", "e\u0301", "x" * 1000, "x" * 1200, "", "last"] + _TEXTS) * 40
    table = pa.table(
        {
            "document": pa.chunked_array([pa.array(["unused", *rows]).slice(1), pa.array(rows[:5])]),
            "extra": np.zeros(len(rows) + 5, dtype=np.int8),
        }
    )
    dataset = Dataset(table)
    config = PreprocessingConfig(
        model_name_or_path="local",
        mode="text",
        text_field="document",
        pack_sequences=pack_sequences,
        max_length=max_length,
        num_proc=1,
    )
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    monkeypatch.setenv(native_bpe.LIBRARY_ENV, "0")
    stock = tokenization.tokenize_dataset(dataset, tokenizer, config)

    def unexpected_map(*args, **kwargs):
        pytest.fail("the Arrow path should not pass through a datasets map or filter")

    monkeypatch.setenv(native_bpe.LIBRARY_ENV, str(library))
    monkeypatch.setattr(tokenization, "coordinated_map", unexpected_map)
    monkeypatch.setattr(tokenization, "coordinated_filter", unexpected_map)
    config.num_proc = 4
    direct = tokenization.tokenize_dataset(dataset, tokenizer, config)

    # The tokenize stage on its own keeps every id, packed config or not: the rows are the stock rows.
    assert direct.features == stock.features
    assert direct[:] == stock[:]

    if pack_sequences:
        # A bake that packs with bfd asks the encoder to stop at max_length ids (its EOS follows the cut): its rows hold
        # the stock rows' first max_length ids, which the pack cuts to anyway.
        baked = tokenization.tokenize_dataset(dataset, tokenizer, config, stop_at_max_length=True)
        assert [row[:max_length] for row in baked[:]["input_ids"]] == [
            row[:max_length] for row in stock[:]["input_ids"]
        ]
        assert max(len(row) for row in baked[:]["input_ids"]) <= max_length + 1
        assert sum(len(row) for row in baked[:]["input_ids"]) < sum(len(row) for row in stock[:]["input_ids"])
    else:
        # nothing is cut for the padded rows beyond the stock truncation, flag or not
        flagged = tokenization.tokenize_dataset(dataset, tokenizer, config, stop_at_max_length=True)
        assert flagged[:] == stock[:]


def _same(left, right) -> bool:
    if left is None or right is None:
        return left is None and right is None
    return left.keys() == right.keys() and all(
        left[k].dtype == right[k].dtype and np.array_equal(left[k], right[k]) for k in left
    )


def _reader(library):
    lib = native_bpe._load(str(library))
    return lambda text: native_bpe_json.read_spec(text, lib)


@pytest.mark.parametrize("ignore_merges", [True, False])
def test_the_c_reader_gives_the_tables_json_loads_gives(library, ignore_merges):
    """Compact and indented text, escaped and raw spellings, both merge formats and either key order read alike."""
    read = _reader(library)
    spec = json.loads(_tokenizer(_O200K, ignore_merges).to_str())
    spec["model"]["vocab"]['q"\\\n\t\u0001\U0001f600'] = len(spec["model"]["vocab"]) + 50  # spellings escaped or raw
    pairs = {"strings": [" ".join(m) for m in spec["model"]["merges"]], "lists": spec["model"]["merges"]}
    for merges in pairs.values():
        model = {**spec["model"], "merges": merges}
        flipped = {"merges": merges, **{k: v for k, v in model.items() if k != "merges"}}
        for variant in ({**spec, "model": model}, {**spec, "model": flipped}):
            for text in (json.dumps(variant), json.dumps(variant, indent=2), json.dumps(variant, ensure_ascii=False)):
                parsed = read(text)
                assert parsed is not None
                assert _same(native_bpe_tables._tables(parsed), native_bpe_tables._tables(json.loads(text)))


def test_the_c_reader_leaves_to_json_loads_what_it_does_not_read_alike(library):
    """A refusal hands the text to json.loads, so the tables match whatever the text holds."""
    read = _reader(library)
    text = _tokenizer(_O200K, True).to_str()
    spec = json.loads(text)
    vocab_at = text.index('"vocab":{') + len('"vocab":{')
    refused = {
        "duplicate key": text[:vocab_at] + '"a":0,' + text[vocab_at:],
        "lone surrogate": text[:vocab_at] + '"\\ud800":9999,' + text[vocab_at:],
        "float id": text[:vocab_at] + '"zz":9999.0,' + text[vocab_at:],
        "negative id": text[:vocab_at] + '"zz":-1,' + text[vocab_at:],
        "shared id": text[:vocab_at] + '"zz":0,' + text[vocab_at:],
        "mixed merges": json.dumps({**spec, "model": {**spec["model"], "merges": ["a b", ["a", "b"]]}}),
        "unknown merge": json.dumps({**spec, "model": {**spec["model"], "merges": [["a", "ééé"]]}}),
        "no merges": json.dumps({**spec, "model": {k: v for k, v in spec["model"].items() if k != "merges"}}),
        "trailing text": text + "x",
        "second model": text[:-1] + ',"model":{}}',
    }
    for name, variant in refused.items():
        assert read(variant) is None, name
    assert native_bpe_tables.read_tables(refused["duplicate key"], read) is not None


def test_a_tokenizer_saved_to_a_folder_reads_ahead_and_keeps_tables_its_backend_owns(monkeypatch, tmp_path, caplog):
    monkeypatch.delenv(native_bpe.LIBRARY_ENV, raising=False)
    monkeypatch.setenv("HALO_SCRATCH", str(tmp_path))
    monkeypatch.setattr(native_bpe, "_ahead", [])
    monkeypatch.setattr(native_bpe, "_read_ahead", {})
    folder = tmp_path / "tokenizer"
    PreTrainedTokenizerFast(tokenizer_object=_tokenizer(_O200K, True), eos_token="</s>").save_pretrained(folder)
    native_bpe.build_ahead(str(folder))
    backend = PreTrainedTokenizerFast.from_pretrained(folder).backend_tokenizer
    native = native_bpe.build_native_bpe(backend, source=str(folder))
    assert native.serialized is None, "taken from the read ahead, not yet checked"
    rows = [*_TEXTS, "", None]
    table = native.encode_arrow(pa.chunked_array([pa.array(rows)]), None, None, 3, with_mask=False)
    assert native.serialized == backend.to_str()
    stock = [e.ids for e in backend.encode_batch_fast([t for t in rows if t], add_special_tokens=False) if e.ids]
    assert table["input_ids"].to_pylist() == stock
    assert "differs from its tokenizer.json" not in caplog.text
    assert native_bpe._read_ahead == {}, "a read ahead serves one encoder"


@pytest.mark.parametrize("arrow", [True, False], ids=["arrow", "batch"])
def test_a_backend_that_changed_after_its_file_was_read_encodes_with_its_own_tables(
    monkeypatch, tmp_path, caplog, arrow
):
    monkeypatch.delenv(native_bpe.LIBRARY_ENV, raising=False)
    monkeypatch.setenv("HALO_SCRATCH", str(tmp_path))
    monkeypatch.setattr(native_bpe, "_ahead", [])
    monkeypatch.setattr(native_bpe, "_read_ahead", {})
    folder = tmp_path / "tokenizer"
    PreTrainedTokenizerFast(tokenizer_object=_tokenizer(_O200K, True)).save_pretrained(folder)
    native_bpe.build_ahead(str(folder))
    backend = PreTrainedTokenizerFast.from_pretrained(folder).backend_tokenizer
    backend.add_special_tokens(["<|new|>", "quick"])
    rows = [*_TEXTS, "the quick<|new|>fox<|new|>"]
    stock = [e.ids for e in backend.encode_batch_fast(rows, add_special_tokens=False) if e.ids]
    native = native_bpe.build_native_bpe(backend, source=str(folder))
    if arrow:
        ids = native.encode_arrow(pa.chunked_array([pa.array(rows)]), None, None, 2, with_mask=False)
        assert ids["input_ids"].to_pylist() == stock
    else:
        assert native.encode(rows, None, None, None)[1].tolist() == sum(stock, [])
    assert "differs from its tokenizer.json" in caplog.text
    assert native.serialized == backend.to_str()


def test_concurrent_first_encodes_keep_the_model_until_its_workers_finish(library, monkeypatch):
    backend = _tokenizer(_O200K, True)
    ahead = native_bpe.build_native_bpe(backend, str(library))
    assert ahead is not None
    backend.add_special_tokens(["<|new|>"])
    native = native_bpe.NativeBpe(ahead.library, backend, ahead.tables, None)
    column = pa.chunked_array([pa.array(["quick<|new|>fox"])])
    entered, release = threading.Event(), threading.Event()
    encode = native.lib.native_bpe_encode_column

    def pause_first(model, *args):
        if not entered.is_set():
            tables = native.tables
            entered.set()
            assert release.wait(5)
            if tables is not native.tables:
                return -1
        return encode(model, *args)

    def encode_rows():
        return native.encode_arrow(column, None, None, 2, with_mask=False)

    monkeypatch.setattr(native.lib, "native_bpe_encode_column", pause_first)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(encode_rows)
        try:
            assert entered.wait(5)
            second = pool.submit(encode_rows)
            with pytest.raises(TimeoutError):
                second.result(timeout=0.5)
        finally:
            release.set()
    stock = backend.encode("quick<|new|>fox", add_special_tokens=False).ids
    for future in (first, second):
        result = future.result()
        assert result is not None
        assert result["input_ids"].to_pylist() == [stock]


def test_a_backend_the_encoder_does_not_cover_after_its_file_was_read_goes_the_stock_way(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.delenv(native_bpe.LIBRARY_ENV, raising=False)
    monkeypatch.setenv("HALO_SCRATCH", str(tmp_path))
    monkeypatch.setattr(native_bpe, "_ahead", [])
    monkeypatch.setattr(native_bpe, "_read_ahead", {})
    compiled_library.report_unavailable.cache_clear()
    folder = tmp_path / "tokenizer"
    PreTrainedTokenizerFast(tokenizer_object=_tokenizer(_O200K, True)).save_pretrained(folder)
    native_bpe.build_ahead(str(folder))
    backend = PreTrainedTokenizerFast.from_pretrained(folder).backend_tokenizer
    backend.normalizer = normalizers.NFKC()
    native = native_bpe.build_native_bpe(backend, source=str(folder))
    assert native.encode_arrow(pa.chunked_array([pa.array(_TEXTS)]), None, None, 2, with_mask=False) is None
    assert "does not cover this tokenizer configuration" in capsys.readouterr().err


def test_a_check_that_fails_sends_the_column_the_stock_way(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv(native_bpe.LIBRARY_ENV, raising=False)
    monkeypatch.setenv("HALO_SCRATCH", str(tmp_path))
    monkeypatch.setattr(native_bpe, "_ahead", [])
    monkeypatch.setattr(native_bpe, "_read_ahead", {})
    compiled_library.report_unavailable.cache_clear()
    folder = tmp_path / "tokenizer"
    PreTrainedTokenizerFast(tokenizer_object=_tokenizer(_O200K, True)).save_pretrained(folder)
    native_bpe.build_ahead(str(folder))
    backend = PreTrainedTokenizerFast.from_pretrained(folder).backend_tokenizer
    native = native_bpe.build_native_bpe(backend, source=str(folder))

    def broken():
        raise MemoryError("no room for the serialization")

    monkeypatch.setattr(native, "_own_tables", broken)
    assert native.encode_arrow(pa.chunked_array([pa.array(_TEXTS)]), None, None, 2, with_mask=False) is None
    assert "MemoryError checking the tables read ahead" in capsys.readouterr().err


def test_more_pieces_than_the_piece_cache_holds_keep_the_stock_ids(library):
    """Distinct short pieces past the cache's capacity evict each other, and pieces past its byte limit skip it."""
    backend = _tokenizer(_O200K, False)
    native = native_bpe.build_native_bpe(backend, str(library))
    rng = np.random.default_rng(0)
    letters = np.array(list("abcdefghijklmnopqrstuvwxyz"))
    words = ["".join(rng.choice(letters, size=n)) for n in rng.integers(2, 20, size=200_000)]
    rows = [" ".join(words[i : i + 1000]) for i in range(0, len(words), 1000)] * 2
    stock = sum((e.ids for e in backend.encode_batch_fast(rows, add_special_tokens=False)), [])
    assert native.encode(rows, None, None, None)[1].tolist() == stock
    table = native.encode_arrow(pa.chunked_array([pa.array(rows)]), None, None, 4, with_mask=False)
    assert table["input_ids"].combine_chunks().values.to_numpy().tolist() == stock


def _class_points(bit: int) -> np.ndarray:
    """The code points of one class bit, scanned over the whole range."""
    points = np.arange(0x110000, dtype=np.uint32)
    points = points[(points < 0xD800) | (points >= 0xE000)]
    found = [
        points[begin:end]
        for begin, end in native_bpe_classes._spans(
            native_bpe_classes.CLASSES[bit] + "+", native_bpe_classes._text(points)
        )
    ]
    return np.concatenate(found) if found else np.zeros(0, np.uint32)


@pytest.mark.parametrize("shards", [1, 3, 4])
def test_the_class_table_is_the_one_a_whole_range_scan_gives(shards):
    """The union scan covers every class and blocks of code points are independent, so a sharded table is the one six
    scans of the whole range give."""
    built = native_bpe_classes.build_classes(shards)
    direct = np.zeros(0x110000, dtype=np.uint8)
    for bit in range(len(native_bpe_classes.CLASSES)):
        direct[_class_points(bit)] |= 1 << bit
    assert np.array_equal(built, direct)


def test_arrow_workspace_windows_preserve_order_and_masks(library, monkeypatch, caplog):
    monkeypatch.setattr(native_bpe, "_ARROW_WINDOW_IDS", 8192)
    backend = _tokenizer(_O200K, True)
    native = native_bpe.build_native_bpe(backend, str(library))
    rows = ["a" * 400 if i == 127 else f"sample row {i}" for i in range(1300)]
    first = pa.array(["ignored first", *rows[:900], "ignored last"]).slice(1, 900)
    empty = pa.array([], type=pa.string())
    column = pa.chunked_array([empty, first, empty, pa.array(rows[900:])])
    table = native.encode_arrow(column, 21, 17, 4, with_mask=True)
    expected = [e.ids[:21] + [17] for e in backend.encode_batch_fast(rows, add_special_tokens=False)]
    assert table["input_ids"].to_pylist() == expected
    assert table["attention_mask"].to_pylist() == [[1] * len(ids) for ids in expected]
    assert "stock fallback" not in caplog.text


def test_arrow_validates_each_live_row_even_after_the_token_cap(library, capsys):
    backend = _tokenizer(_O200K, True)
    native = native_bpe.build_native_bpe(backend, str(library))
    compiled_library.report_unavailable.cache_clear()
    offsets = pa.py_buffer(np.array([0, 3, 5, 6], dtype=np.int32))
    # The null row holds invalid bytes, and the next code point straddles the two live rows.
    raw = pa.py_buffer(b"\xed\xa0\x80a\xc3\xa9")
    chunk = pa.Array.from_buffers(pa.string(), 3, [pa.py_buffer(b"\x06"), offsets, raw])
    assert native.encode_arrow(pa.chunked_array([chunk]), 1, None, 2, with_mask=False) is None
    assert capsys.readouterr().err.count("fell back to the STOCK path") == 1

    valid_offsets = pa.py_buffer(np.array([0, 3, 6, 6], dtype=np.int32))
    valid = pa.Array.from_buffers(pa.string(), 3, [pa.py_buffer(b"\x06"), valid_offsets, raw])
    table = native.encode_arrow(pa.chunked_array([valid]), 1, None, 2, with_mask=False)
    assert table["input_ids"].to_pylist() == [backend.encode("aé", add_special_tokens=False).ids[:1]]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
