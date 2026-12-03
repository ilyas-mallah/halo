"""``import halo`` turns expandable segments on only when no allocator name is set, and the plan reads what torch
applies."""

import os
import subprocess
import sys

import pytest

from halo.env import TORCH_ALLOCATOR_CONFIG_NAMES, expandable_segments_active

PRINT_NAMES = "import os, halo; print([os.environ.get(n) for n in ('PYTORCH_CUDA_ALLOC_CONF', 'PYTORCH_ALLOC_CONF')])"


def _imported_with(**set_names: str) -> str:
    env = {k: v for k, v in os.environ.items() if k not in TORCH_ALLOCATOR_CONFIG_NAMES}
    out = subprocess.run(
        [sys.executable, "-c", PRINT_NAMES], env={**env, **set_names}, capture_output=True, text=True, check=True
    )
    return out.stdout.strip().splitlines()[-1]


def test_import_sets_expandable_segments_when_no_name_is_set():
    assert _imported_with() == "['expandable_segments:True', None]"


def test_a_set_allocator_name_wins_and_nothing_is_added():
    assert _imported_with(PYTORCH_ALLOC_CONF="max_split_size_mb:512") == "[None, 'max_split_size_mb:512']"
    assert _imported_with(PYTORCH_CUDA_ALLOC_CONF="") == "['', None]"


@pytest.mark.parametrize(
    ("names", "active"),
    [
        ({}, False),
        ({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}, True),
        ({"PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:512, expandable_segments:True"}, True),
        ({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False"}, False),
        # torch reads the first set name only.
        ({"PYTORCH_CUDA_ALLOC_CONF": "", "PYTORCH_ALLOC_CONF": "expandable_segments:True"}, False),
        ({"PYTORCH_ALLOC_CONF": "expandable_segments:True"}, True),
    ],
)
def test_expandable_segments_active_reads_the_name_torch_applies(monkeypatch, names, active):
    for name in TORCH_ALLOCATOR_CONFIG_NAMES:
        monkeypatch.delenv(name, raising=False)
    for name, value in names.items():
        monkeypatch.setenv(name, value)
    assert expandable_segments_active() is active


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
