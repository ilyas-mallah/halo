#!/usr/bin/env python
"""The three levers cut from the Mistral entry (the retention gate with its split checkpoint, the presence agreement
skip and the lm_head own FSDP unit) leave no symbol, no env name and no doc line behind, and the full checkpoint path
is the base's: the four files the gate rewrote are byte for byte the base's blobs."""

import hashlib
import re

import pytest

from tests.common.repo import REPO_ROOT

CUT_NAMES = (
    "HALO_SKIP_PRESENCE_AGREEMENT",
    "HALO_LM_HEAD_OWN_FSDP_UNIT",
    "HALO_MISTRAL_SPLIT_CHECKPOINT_MIB",
    "HALO_MISTRAL_RETAIN_MARGIN_MIB",
    "RetentionGate",
    "mistral4_retention",
    "gate_up_budget",
    "_halo_checkpoint_wrapper",
    "observe_backward_end",
    "retained_layers",
    "layers_that_fit",
    "_install_early_head_reduce",
    "early_head_reduce",
)
TEXT_SUFFIXES = {".py", ".md", ".yaml", ".yml", ".json", ".toml", ".sh", ".txt", ".jinja", ".c", ".h", ".cfg"}
SCANNED = (
    "halo",
    "scripts",
    "tests",
    "agent-docs",
    "human-docs",
    "competition",
    "examples",
    "launcher-configs",
    "docker",
)

# The files the gate rewrote, with the git blob id each has in the base 12fac07e14228bdd873c2dd06283f4f0325bb36f.
BASE_BLOBS = {
    "halo/distributed/expert_parallel/families/mistral4.py": "2873e873a64defe637f86b0ab3ad112ac8d6a460",
    "halo/trainers/parallelism/ep_layers.py": "eebf6e779f2049b8a39bbc8ee76a7513f659c237",
    "halo/models/gradient_checkpointing.py": "45ca60dac3c72b7a61014d014a81367b7c81c9f5",
    "halo/kernels/grouped_mm.py": "caa8f1f81608d7858c05d97a7874c28ca37973b9",
}


def _blob_id(path: str) -> str:
    content = (REPO_ROOT / path).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest()  # git's own object id


def _scanned_files():
    me = REPO_ROOT / "tests/cpu/parallelism/test_mistral_cut_levers.py"
    for top in (*SCANNED, *(path.name for path in REPO_ROOT.glob("*.md"))):
        root = REPO_ROOT / top
        for path in [root] if root.is_file() else root.rglob("*"):
            if path != me and path.is_file() and path.suffix in TEXT_SUFFIXES and "__pycache__" not in path.parts:
                yield path


def test_no_symbol_env_name_or_doc_line_of_a_cut_lever_remains():
    pattern = re.compile("|".join(re.escape(name) for name in CUT_NAMES))
    found = []
    scanned = 0
    for path in _scanned_files():
        scanned += 1
        for number, line in enumerate(path.read_text(errors="ignore").splitlines(), 1):
            if pattern.search(line):
                found.append(f"{path.relative_to(REPO_ROOT)}:{number}: {line.strip()[:100]}")
    assert scanned > 1000, "the scan must reach the tree"
    assert not found, "\n".join(found)


def test_no_halo_module_reads_a_cut_switch():
    reads = set()
    for path in (REPO_ROOT / "halo").rglob("*.py"):
        reads |= {
            name
            for name in re.findall(r"env_(?:flag|int|float|str)\(\s*[\"'](HALO_[A-Z0-9_]+)", path.read_text())
            if "PRESENCE" in name or "HEAD_OWN" in name or "RETAIN" in name or "SPLIT_CHECKPOINT" in name
        }
    assert not reads, reads


def test_the_forward_prefetch_is_the_only_switch_the_fsdp_wrap_reads():
    """The presence agreement runs on every backward of a composite's groups and the lm_head stays in the root group:
    the wrap reads no env knob but the prefetch."""
    text = (REPO_ROOT / "halo/distributed/fsdp.py").read_text()
    assert set(re.findall(r"env_\w+\(\s*[\"'](HALO_[A-Z0-9_]+)", text)) == {"HALO_FSDP_FORWARD_PREFETCH"}
    assert "_agree_unsharded_grad_presence(group)" in text


@pytest.mark.parametrize("path", sorted(BASE_BLOBS))
def test_the_full_checkpoint_path_is_the_bases(path):
    assert _blob_id(path) == BASE_BLOBS[path], f"{path} is no longer the base's file: the checkpoint path moved"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
