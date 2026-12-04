"""What importing the SFT entry point costs before the first step: the module trees a plain causal-LM row never
reaches, and the module budget of that import.

``peft`` and ``trl.trainer`` are not asserted absent, and no Halo door into them can be: TRL's own ``SFTConfig``
imports both on the entry point's first line (``transformers.training_args`` reaches ``peft`` through
``trainer_utils``, and ``trl``'s package root imports its trainer package), so they are in ``sys.modules`` however
Halo's own modules are written. What Halo buys by deferring is real for the rest of this list: a modeling module per
family pulls in fla's kernel tree, Liger's fused-model package or a task head that this row never runs.

The budget is measured, not derived. ``len(sys.modules)`` is deterministic for a dependency set, so a deliberate
dependency bump is what raises it; the wall clock is a gross-regression tripwire beside it.
"""

import pytest

from tests.common.repo import probe_findings

_MARKER = "startup-imports:"
# Measured at the deferral: 6616 modules. Headroom is for a dependency bump's own modules; the trees this guard names
# above are hundreds, so one of them coming back crosses it.
_BUDGET_MODULES = 6800
# Three times the measured cold import; only a change that puts whole package trees back moves it.
_BUDGET_SECONDS = 60.0

_PROBE = """
import sys
import time

# Every one of these is a module tree the row's plain causal-LM path launches none of: fla's gated-delta kernels,
# context parallelism's ulysses model, the sequence-classification heads, Liger's fused-model package, and the
# modeling module of each family whose patch set imports on the way to its own.
UNREACHABLE = (
    "fla",
    "halo.distributed.context_parallel.families",
    "halo.distributed.context_parallel.gated_delta",
    "halo.distributed.context_parallel.ulysses_model",
    "halo.models.upstream.seq_cls_heads",
    "liger_kernel.transformers.model",
    "transformers.models.glm5_next.modeling_glm5_next",
    "transformers.models.qwen3_5.modeling_qwen3_5",
    "transformers.models.qwen4_exp.modeling_qwen4_exp",
)

start = time.perf_counter()
import scripts.training.sft  # noqa: E402, F401

elapsed = time.perf_counter() - start

findings = [f"loaded {name}" for name in UNREACHABLE if name in sys.modules]
findings.append(f"modules {len(sys.modules)}")
findings.append(f"seconds {elapsed:.1f}")
print("startup-imports:" + "|".join(findings))
"""


@pytest.fixture(scope="module")
def findings() -> list[str]:
    """The probe's findings, from one fresh interpreter: the cost of importing the entry point is paid once."""
    return probe_findings(_PROBE, _MARKER)


def _reported(findings: list[str], key: str) -> float:
    value = next(finding for finding in findings if finding.startswith(f"{key} "))
    return float(value.removeprefix(f"{key} "))


def test_unreachable_packages_stay_out_of_the_import(findings, subtests):
    for finding in findings:
        with subtests.test(finding):
            assert not finding.startswith("loaded "), (
                f"importing scripts.training.sft loads {finding.removeprefix('loaded ')}, which this row never runs: "
                f"move the import into the code that uses it"
            )


def test_cold_import_budget(findings):
    assert _reported(findings, "modules") <= _BUDGET_MODULES, (
        f"importing scripts.training.sft loads {_reported(findings, 'modules')} modules, over the {_BUDGET_MODULES} "
        f"budget: a module tree came back at module scope"
    )
    assert _reported(findings, "seconds") <= _BUDGET_SECONDS, (
        f"importing scripts.training.sft takes {_reported(findings, 'seconds')}s, over the {_BUDGET_SECONDS}s budget"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
