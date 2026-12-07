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

_PROBE = (
    "import sys\n"
    "import scripts.training.grpo.offline\n"
    f"watched = {_GENERATION_STACK!r}\n"
    "print('PROBE', ' '.join(name for name in watched if name in sys.modules))\n"
)


def _run_probe(code: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False, cwd=str(REPO_ROOT)
    )


def _probe_words(out: subprocess.CompletedProcess) -> list[str]:
    """What the probe printed after its marker: the imports print log lines of their own to stdout."""
    return [line.removeprefix("PROBE").split() for line in out.stdout.splitlines() if line.startswith("PROBE")][-1]


def test_the_entry_imports_no_part_of_the_generation_stack():
    out = _run_probe(_PROBE)
    assert out.returncode == 0, out.stderr
    assert _probe_words(out) == [], f"the entry imported {_probe_words(out)}"


def test_the_generation_callback_is_importable_where_the_run_builds_it():
    """The trim is a deferral, not a removal: a run that generates still reaches the callback."""
    out = _run_probe(
        "from halo.callbacks.generate_examples import GenerateExamplesCallback as c;print('PROBE', c.__name__)"
    )
    assert out.returncode == 0, out.stderr
    assert _probe_words(out) == ["GenerateExamplesCallback"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
