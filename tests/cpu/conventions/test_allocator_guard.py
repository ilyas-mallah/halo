"""The allocator guard: expandable segments for the head's allocator, and nothing that reaches the base.

The head side is ``halo/``, which no kit file hashes and which the base side never runs: a launch starts the halo of the
tree it was launched from, and the base side runs an export of the base commit. One call ahead of torch's first allocation,
which writes only under ``HALO_GEMMA_KH1``, is therefore a per side switch. These cases hold the four things the lever needs to be one: the conf
lands on the name PyTorch reads, only when the run carries none, before the import that could allocate, and the hashed
kit file set is the one this branch was cut from.
"""

import ast
import os

import pytest
import yaml

from halo.env import (
    ALLOCATOR_CONF_NAME,
    ALLOCATOR_CONF_NAMES,
    ALLOCATOR_GUARD_ENV,
    EXPANDABLE_SEGMENTS_CONF,
    apply_expandable_segments,
)
from scripts.benchmarks.reference import provenance
from scripts.benchmarks.reference.rows import REPO_ROOT, ROWS_FILE

# The judged row this branch carries, whose fit the guard is meant to lower.
ROW = "gemma4-26b-a4b-sft-ep8"

# The package the kit's modules live in; its ``compare`` is the driver that launches both sides.
KIT_PACKAGE = "scripts.benchmarks.reference"

# The hashed kit file set at the commit this branch starts from (``opt-gemma-final``, 42a6abefe): every file
# ``provenance.REQUIRED_KIT_FILES`` and ``provenance.KIT_PACKAGE_FILES`` name that the tree holds, by sha256. A kit file
# that moved would be the head measuring a workload its own base was not launched with, which the block refuses, so this
# table is the check that the guard stayed inside ``halo/``.
KIT_AT_BASE = {
    "scripts/benchmarks/reference/compare.py": "efa3e05b0ca11f247a03fbe4b2fd40e36817fe54b2347093ef78a568c124f1d2",
    "scripts/benchmarks/reference/rows.py": "d04fbde7f6a55e7356676b4d004265532c6cf7c916ae74d4a588922e6e7f9d5a",
    "scripts/benchmarks/reference/provenance.py": "6c7d9bda014662c94b3d5c37665bea29c9c1894a8a226fe3866773cb6a84aed6",
    "scripts/benchmarks/reference/host.py": "5f574446dd8618078d6085160a1425649212ef2df420024234b5b930e5bd33a5",
    "scripts/benchmarks/reference/launching.py": "c785ce19cb84d6ff03142c3f34a06107cf204883d5682f9ad1bf3f40f166bd77",
    "scripts/benchmarks/reference/judging.py": "37f3181cfbd2abbc6168be30afe6be374cdb2a24ab9167dcf576d33b9b0ddabc",
    "scripts/benchmarks/reference/recording.py": "da224509c6dd0096b8dc833ed6f301726652babf03cb8a7d6709c4d34ee959db",
    "scripts/benchmarks/reference/data.py": "6612ccef1a3e1f726aaf0b6d9534cae97c51023ac8757ce21a0f581508c74ef8",
    "scripts/benchmarks/reference/canonical.py": "334a061279052b0dcccd49f5812c45c4071773c7648d0c2396c847d108c415ec",
    "scripts/benchmarks/reference/preference_data.py": "c7ba841ee4e64ef36878e51173814565fc6e4b5efada06509e70ab75fbfa29e8",
    "scripts/benchmarks/reference/labelled_data.py": "5f805ca7d197b885c8a89590a7e0ab9441c137e8d6f9771527d6178c18db50bc",
    "scripts/benchmarks/reference/rollouts.py": "94ac934bc24f882aed3ab40bf56e43b8715d9045ec13da1824cb1867c8875a47",
    "scripts/benchmarks/reference/preparation.py": "f03686383a126ed11047d0a58cc8a1d90835c44418d3e6009f99c3d7df9ea07d",
    "scripts/benchmarks/reference/rl_metrics.py": "42f6de184b6e1bc6ca88806fdbfbe95035e30c7a191ad3b22b329425c3470f65",
    "scripts/benchmarks/reference/rows.yaml": "dc9b1b2ffb49ab14c8ce13560b874b531c0f62e52acbe5ca483ca8750760e211",
    "tests/common/equivalence/revisions.py": "34a84b78f94219ccbb5ab2322cba199fb55440cf31d5eed713fb4a019c9def56",
    "tests/common/ports.py": "d16162ddf249b2407162d50b7ef5f47e7e6e5f07b422445e16ef374e32973507",
    "tests/common/repo.py": "444633217890b095c15027d00621efbdbe227df17014c983c444a9f12e13f608",
    "tests/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "tests/common/__init__.py": "ccc187b4d731f3e83a2a68657efa90df4c737a9022473171892bed340b53cc17",
    "tests/common/equivalence/__init__.py": "a8abd0f0c4cee2b1019dbc9d2e1fd59e70776412d577852043d578b8551f125d",
}


def _unset(monkeypatch) -> None:
    for name in ALLOCATOR_CONF_NAMES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(ALLOCATOR_GUARD_ENV, "1")


def test_the_guard_writes_the_conf_pytorch_reads(monkeypatch):
    _unset(monkeypatch)
    assert apply_expandable_segments() is True
    assert os.environ[ALLOCATOR_CONF_NAME] == EXPANDABLE_SEGMENTS_CONF


def test_the_guard_is_off_unless_asked(monkeypatch):
    _unset(monkeypatch)
    monkeypatch.delenv(ALLOCATOR_GUARD_ENV)
    assert apply_expandable_segments() is False
    assert ALLOCATOR_CONF_NAME not in os.environ
    monkeypatch.setenv(ALLOCATOR_GUARD_ENV, "0")
    assert apply_expandable_segments() is False
    assert ALLOCATOR_CONF_NAME not in os.environ


def test_a_conf_the_run_carries_is_kept(subtests, monkeypatch):
    for name in ALLOCATOR_CONF_NAMES:
        with subtests.test(name):
            _unset(monkeypatch)
            monkeypatch.setenv(name, "max_split_size_mb:512")
            assert apply_expandable_segments() is False
            assert os.environ[name] == "max_split_size_mb:512"
            assert ALLOCATOR_CONF_NAME not in os.environ or name == ALLOCATOR_CONF_NAME


def test_a_blank_conf_counts_as_unset(monkeypatch):
    """compose's ``${VAR:-}`` and a blank ``--env-file`` line export the name empty, which sets nothing."""
    _unset(monkeypatch)
    monkeypatch.setenv(ALLOCATOR_CONF_NAMES[1], "")
    assert apply_expandable_segments() is True
    assert os.environ[ALLOCATOR_CONF_NAME] == EXPANDABLE_SEGMENTS_CONF


def test_a_second_call_writes_nothing(monkeypatch):
    _unset(monkeypatch)
    assert apply_expandable_segments() is True
    assert apply_expandable_segments() is False


def test_the_call_precedes_the_torch_import():
    """A conf written after the first allocation reaches nothing, and the import is what allocates."""
    tree = ast.parse((REPO_ROOT / "halo/__init__.py").read_text(encoding="utf-8"))
    torch_line = next(
        node.lineno
        for node in tree.body
        if isinstance(node, ast.Import) and any(a.name == "torch" for a in node.names)
    )
    calls = [
        node.lineno
        for node in tree.body
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "apply_expandable_segments"
    ]
    assert len(calls) == 1, f"the guard is called {len(calls)} times at module level of halo/__init__.py"
    assert calls[0] < torch_line, (
        f"halo/__init__.py calls the guard at line {calls[0]}, after its import torch at line {torch_line}"
    )


def test_the_write_happens_in_the_call_and_not_at_import():
    """Reading ``halo.env`` runs ``halo/__init__.py``; a write at module level would fire for every halo process, a
    command line tool's included. The one assignment is inside the guard, which the launcher's own tree calls."""
    tree = ast.parse((REPO_ROOT / "halo/env.py").read_text(encoding="utf-8"))
    writes = [
        node.lineno
        for node in tree.body
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Subscript) for t in node.targets)
    ]
    assert not writes, f"halo/env.py writes os.environ at module level on line(s) {writes}"
    guard = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "apply_expandable_segments"
    )
    inside = [
        node.lineno
        for node in ast.walk(guard)
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Subscript) for t in node.targets)
    ]
    assert len(inside) == 1, f"the guard writes os.environ {len(inside)} times"


def test_the_kit_file_set_is_the_one_this_branch_was_cut_from():
    """``provenance.KIT_MODULES``, its helpers and the packages above them, by sha256, at the commit this branch starts
    from. The guard adds no row to one of them and edits none: the base is launched with the head's copy of the kit, so
    a kit file that moved would make the block name a reference row that was not measured."""
    hashed = (*provenance.REQUIRED_KIT_FILES, *provenance.KIT_PACKAGE_FILES)
    absent = {path for path in hashed if provenance.entry_sha256(REPO_ROOT / path) is None}
    assert all(path.endswith("__init__.py") for path in absent), (
        f"a hashed kit file is missing from the tree and it is not a package marker: {sorted(absent)}"
    )
    assert set(hashed) - absent == set(KIT_AT_BASE), (
        "the kit's hashed file set changed; regenerate this table from the commit the branch starts from"
    )
    moved = {
        path: (KIT_AT_BASE[path], provenance.entry_sha256(REPO_ROOT / path))
        for path in sorted(set(hashed) - absent)
        if KIT_AT_BASE[path] != provenance.entry_sha256(REPO_ROOT / path)
    }
    assert not moved, f"the guard moved a hashed kit file (base, head): {moved}"


def _driver_import_closure(module: str) -> set[str]:
    """Every module of the kit that importing ``module`` pulls in, by walking its imports inside the kit's package."""
    seen: set[str] = set()
    queue = [module]
    while queue:
        name = queue.pop()
        if name in seen or not (REPO_ROOT / f"{name.replace('.', '/')}.py").is_file():
            continue
        seen.add(name)
        tree = ast.parse((REPO_ROOT / f"{name.replace('.', '/')}.py").read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith(KIT_PACKAGE):
                queue.append(node.module)
    return seen


def test_the_driver_never_imports_halo(subtests):
    """``compare.py`` imports the kit and hands its own ``os.environ`` to both launches
    (``launching.run_launch``), so a module in its import closure that imported halo would set the guard in the driver
    and give it to the base side too. The kit modules that run inside a launch (``recording``, ``data``) do import
    halo, and they run in the launch's own tree, which is the side the guard is meant for."""
    closure = _driver_import_closure(f"{KIT_PACKAGE}.compare")
    assert f"{KIT_PACKAGE}.launching" in closure, "the walk lost launching.py, which is what passes the environment"
    for name in sorted(closure):
        with subtests.test(name):
            tree = ast.parse((REPO_ROOT / f"{name.replace('.', '/')}.py").read_text(encoding="utf-8"))
            imported = [node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module] + [
                alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names
            ]
            assert not [module for module in imported if module.split(".")[0] == "halo"], (
                f"{name} is in the driver's import closure and imports halo, so the guard would reach the base side"
            )


def test_the_row_leaves_the_allocator_to_the_guard():
    """The row's ``env`` map goes to both sides and its config is rendered from the head's copy for both, so the lever
    can only come from ``halo/``. A row that already set an allocator conf would also make the guard stand down."""
    rows = yaml.safe_load(ROWS_FILE.read_text(encoding="utf-8"))
    row = next(row for row in rows["rows"] if row["id"] == ROW)
    assert not set(row.get("env") or {}) & set(ALLOCATOR_CONF_NAMES), (
        f"{ROW} sets an allocator conf of its own, so the guard stands down and the lever does not land"
    )
    config = (REPO_ROOT / row["config"]).read_text(encoding="utf-8")
    assert not [name for name in ALLOCATOR_CONF_NAMES if name in config], (
        f"{ROW}'s config names an allocator conf, which the guard would not overrule"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
