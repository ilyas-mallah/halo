"""What ``python -X importtime`` says about the SFT entry point's import: the cost is read per module from the
interpreter's own report, so a Halo module that does work at import, or pulls a package tree the row never runs back to
module scope, shows up by name and by seconds."""

import subprocess
import sys

import pytest

from tests.common.repo import REPO_ROOT

# Seconds one Halo module may spend in its own body (children excluded): importing defines names, it does no work.
_HALO_SELF_SECONDS = 2.0
# The startup helpers this lever adds import beside what the run already loaded (huggingface_hub, the checkpoint reader).
_STARTUP_MODULES_SECONDS = 1.0
# Three times the measured cold import, as in test_startup_imports.
_ENTRY_SECONDS = 60.0
# Top-level packages the row never runs and Halo's closure must not load at module scope (wandb is not here: trl's base trainer loads it).
_DEFERRED_PACKAGES = ("fla", "clearml")
_STARTUP_MODULES = ("halo.runtime.startup_phases", "halo.model_loading.checkpoint_readahead")


def _parse(report: str) -> dict[str, tuple[float, float]]:
    """``{module: (self seconds, cumulative seconds)}`` from the stderr of ``-X importtime``."""
    modules = {}
    for line in report.splitlines():
        if not line.startswith("import time:"):
            continue
        fields = line.removeprefix("import time:").split("|")
        if len(fields) != 3 or not fields[0].strip().isdigit():
            continue  # the report's own header
        modules[fields[2].strip()] = (int(fields[0]) / 1e6, int(fields[1]) / 1e6)
    return modules


@pytest.fixture(scope="module")
def modules() -> dict[str, tuple[float, float]]:
    """The import report of one fresh interpreter importing the entry point: the cost is paid once."""
    proc = subprocess.run(
        [sys.executable, "-X", "importtime", "-c", "import scripts.training.sft"],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        check=False,
    )
    assert proc.returncode == 0, f"the entry point did not import:\n{proc.stderr[-2000:]}"
    parsed = _parse(proc.stderr)
    assert "scripts.training.sft" in parsed, f"no import report for the entry point:\n{proc.stderr[-2000:]}"
    return parsed


def test_the_entry_point_imports_within_budget(modules):
    seconds = modules["scripts.training.sft"][1]
    assert seconds <= _ENTRY_SECONDS, f"importing scripts.training.sft takes {seconds:.1f}s, over {_ENTRY_SECONDS}s"


def test_no_deferred_package_is_imported_at_module_scope(modules):
    loaded = sorted(name for name in modules if name.split(".")[0] in _DEFERRED_PACKAGES)
    assert not loaded, (
        f"the entry point's import loads {loaded[:5]}, which this row never runs: import it where it is used"
    )


def test_no_halo_module_works_at_import(modules):
    slow = {
        name: round(own, 2)
        for name, (own, _) in modules.items()
        if name.startswith("halo") and own > _HALO_SELF_SECONDS
    }
    assert not slow, f"Halo modules spending over {_HALO_SELF_SECONDS}s in their own body at import: {slow}"


@pytest.mark.parametrize("name", _STARTUP_MODULES)
def test_the_startup_helpers_import_light(modules, name):
    assert name in modules, f"{name} is not on the entry point's import path"
    assert modules[name][1] <= _STARTUP_MODULES_SECONDS, f"{name} takes {modules[name][1]:.2f}s to import"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
