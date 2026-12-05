#!/usr/bin/env python
"""The encoder library built as two units side by side (the tokenizer.json reader and the encoder) has the symbols of
the one unit build, answers as it does, and a unit that fails stops the other compiler."""

from __future__ import annotations

import ctypes
import os
import time
from pathlib import Path

import pytest

from halo.data.pipeline import compiled_library, native_bpe
from tests.cpu.data.test_native_bpe import _QWEN, _TEXTS, _tokenizer

_SYMBOLS = (
    "native_bpe_open",
    "native_bpe_free",
    "native_bpe_encode",
    "native_bpe_encode_arrow",
    "native_bpe_nfc_rows",
    "native_bpe_parse",
    "native_bpe_parsed_id",
    "native_bpe_parsed_free",
)


@pytest.fixture(autouse=True)
def _own_scratch(monkeypatch, tmp_path):
    monkeypatch.delenv(native_bpe.LIBRARY_ENV, raising=False)
    monkeypatch.setenv("HALO_SCRATCH", str(tmp_path / "scratch"))
    compiled_library.report_unavailable.cache_clear()


def _build(tmp_path: Path, units: tuple) -> Path:
    scratch = tmp_path / f"units-{len(units)}"
    library = compiled_library.build_library(native_bpe._SOURCE, native_bpe._FLAGS, scratch, None, units)
    assert library is not None
    return library


def test_two_units_export_what_one_unit_does(tmp_path):
    one = ctypes.CDLL(str(_build(tmp_path, ())))
    two = ctypes.CDLL(str(_build(tmp_path, native_bpe._UNITS)))
    for name in _SYMBOLS:
        assert hasattr(one, name) and hasattr(two, name), name


def test_the_library_native_bpe_builds_is_the_two_unit_one(tmp_path):
    assert native_bpe._UNITS and len(native_bpe._UNITS) == 2
    library = native_bpe.build_native_bpe_library(tmp_path / "s")
    assert library is not None and len(list(library.parent.glob("*.o"))) == 0, "objects are not published"


def test_the_two_builds_read_a_tokenizer_json_and_encode_alike(tmp_path):
    backend = _tokenizer(_QWEN, True)
    ids = []
    for units in ((), native_bpe._UNITS):
        library = _build(tmp_path, units)
        native = native_bpe.build_native_bpe(backend, str(library))
        assert native is not None
        ids.append(native.encode(_TEXTS, None, None, None)[1].tolist())
    assert ids[0] == ids[1]
    stock = [t for row in backend.encode_batch(_TEXTS, add_special_tokens=False) for t in row.ids]
    assert ids[0] == stock


def test_a_unit_that_fails_stops_the_other_compiler(monkeypatch, tmp_path):
    fake = tmp_path / "cc"
    marker = tmp_path / "slow"
    fake.write_text(
        "#!/bin/sh\n"
        'case "$*" in\n'
        # The failing unit waits for the other to be running, else its failure could stop that compiler before it started.
        f"  *HALO_READER_UNIT*) for i in $(seq 100); do [ -s {marker} ] && break; sleep 0.1; done; echo broken >&2; exit 1;;\n"
        f"  *) sleep 60 & echo $! > {marker}; wait;;\n"
        "esac\n"
    )
    fake.chmod(0o755)
    monkeypatch.setenv("CC", str(fake))
    start = time.monotonic()
    assert native_bpe.build_native_bpe_library(tmp_path / "s") is None
    assert time.monotonic() - start < 20
    child = int(marker.read_text())
    for _ in range(50):
        try:
            if Path(f"/proc/{child}/stat").read_text().split()[2] == "Z":
                break
        except OSError:
            break
        time.sleep(0.1)
    else:
        raise AssertionError("the other unit's compiler still runs")
    assert not (tmp_path / "s").exists() or list((tmp_path / "s").iterdir()) == []


def test_the_unit_guards_leave_the_one_unit_source_whole():
    text = native_bpe._SOURCE.read_text()
    assert text.count("#ifndef HALO_READER_UNIT") == 1 and text.count("#ifndef HALO_ENCODER_UNIT") == 1
    assert os.path.isfile(native_bpe._SOURCE)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
