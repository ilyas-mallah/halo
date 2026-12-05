#!/usr/bin/env python
"""The judged entry imports only what its run uses. It used to pull the generation callback at module scope, and that
module carries a tracking client, a pandas table and the Ulysses model: seconds of the launch's import window, paid
before its first log line. A run that never generates imports none of it now.
"""

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]

# What only a generating run reads, and so only it should pay for. wandb, pandas and peft stay out of this list: the
# entry reaches them through halo/trainers/grpo/rollout/completions_logging.py, halo/trainers/grpo/logprob_scoring.py
# and halo/trainers/parallelism/mode_setup.py, which are another cut's, and this one has to leave them alone.
_GENERATION_STACK = ("clearml", "tabulate", "halo.callbacks.generate_examples")

# A library the image half-installs (bitsandbytes without its `kernels` module) may log a warning to stdout while the
# entry imports; the probe's own line carries a mark so the test reads that line alone.
_MARK = "probe: "

_PROBE = (
    f"_MARK = {_MARK!r}\n"
    "import sys\n"
    "import scripts.training.grpo.offline\n"
    f"watched = {_GENERATION_STACK!r}\n"
    "print(_MARK + ' '.join(name for name in watched if name in sys.modules))\n"
)


def _run_probe(code: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False, cwd=str(REPO_ROOT)
    )


def _probe_line(out: subprocess.CompletedProcess) -> str:
    lines = [line.removeprefix(_MARK) for line in out.stdout.splitlines() if line.startswith(_MARK)]
    assert len(lines) == 1, f"the probe printed no single marked line: {out.stdout!r}"
    return lines[0]


def test_the_entry_imports_no_part_of_the_generation_stack():
    out = _run_probe(_PROBE)
    assert out.returncode == 0, out.stderr
    imported = _probe_line(out).split()
    assert imported == [], f"the entry imported {imported}"


def test_the_generation_callback_is_importable_where_the_run_builds_it():
    """The trim is a deferral, not a removal: a run that generates still reaches the callback."""
    out = _run_probe(
        f"from halo.callbacks.generate_examples import GenerateExamplesCallback as c;print({_MARK!r} + c.__name__)"
    )
    assert out.returncode == 0, out.stderr
    assert _probe_line(out) == "GenerateExamplesCallback"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
