#!/usr/bin/env python
"""The class table checked in for the native encoder (``native_bpe_class_table.py``): equal to the one built from the
regex engine, taken only for a ``tokenizers`` release it was verified on and the ``unicodedata`` it was generated for,
and never built when taken."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import tokenizers

from halo.data.pipeline import native_bpe_class_table as checked_in
from halo.data.pipeline import native_bpe_classes


@pytest.fixture(autouse=True)
def _fresh_caches():
    native_bpe_classes.static_classes.cache_clear()
    native_bpe_classes.unicode_classes.cache_clear()
    yield
    native_bpe_classes.static_classes.cache_clear()
    native_bpe_classes.unicode_classes.cache_clear()


def test_the_checked_in_table_is_the_one_the_regex_engine_builds():
    """Fails after an edit of the generator or an upgrade of tokenizers or Python: run
    ``python -m halo.data.pipeline.native_bpe_classes`` and commit the file."""
    assert tokenizers.__version__ in native_bpe_classes.VERIFIED_TOKENIZERS, "build the table under it, then list it"
    assert unicodedata.unidata_version == checked_in.UNIDATA
    built = native_bpe_classes.build_classes()
    table = native_bpe_classes.static_classes()
    assert table is not None
    assert table.dtype == np.uint8 and table.size == 0x110000
    assert np.array_equal(table, built)


def test_the_table_is_taken_without_building_one(monkeypatch):
    def refuse():
        raise AssertionError("the class table was built")

    monkeypatch.setattr(native_bpe_classes, "build_classes", refuse)
    assert native_bpe_classes.unicode_classes(None) is native_bpe_classes.static_classes()


@pytest.mark.parametrize("name", ["unicodedata", "tokenizers"])
def test_another_version_builds_the_table(monkeypatch, name):
    if name == "unicodedata":
        monkeypatch.setattr(unicodedata, "unidata_version", "0.0.0")
    else:
        monkeypatch.setattr(tokenizers, "__version__", "0.0.0")
    built = np.full(0x110000, 7, dtype=np.uint8)
    monkeypatch.setattr(native_bpe_classes, "build_classes", lambda: built)
    assert native_bpe_classes.static_classes() is None
    assert native_bpe_classes.unicode_classes(None) is built


def test_the_locked_tokenizers_release_is_verified():
    lock = Path(__file__).resolve().parents[3] / "uv.lock"
    entry = re.search(r'name = "tokenizers"\nversion = "([^"]+)"', lock.read_text())
    assert entry is not None and entry.group(1) in native_bpe_classes.VERIFIED_TOKENIZERS


def test_a_table_that_does_not_hash_as_generated_is_not_taken(monkeypatch):
    altered = SimpleNamespace(UNIDATA=checked_in.UNIDATA, SHA256="0" * 64, DATA=checked_in.DATA)
    monkeypatch.setattr(native_bpe_classes, "_TABLE", altered)
    assert native_bpe_classes.static_classes() is None


def test_the_table_is_read_only_and_saved_beside_a_library_as_before(tmp_path):
    table = native_bpe_classes.static_classes()
    assert table is not None and not table.flags.writeable
    saved = native_bpe_classes.save_classes(tmp_path / "native_bpe.so")
    assert [p.read_bytes() for p in saved] == [table.tobytes()]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
