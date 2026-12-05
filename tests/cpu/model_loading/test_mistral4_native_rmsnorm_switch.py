"""``HALO_MISTRAL_NATIVE_RMSNORM`` serves Mistral4RMSNorm through torch's fused ``F.rms_norm`` instead of Liger's Triton
kernel, which costs the host 456 us a call on the forward's main thread: on by default since B300 job
20261205-135656-mistral-b300-job2-b300 measured 1.166x on it, loud when on, and ``0``/``off`` restores Liger. The
native norm agrees with the eager norm to bf16 rounding, not to the bit."""

import dataclasses
import importlib
import logging
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from transformers.models.mistral4.modeling_mistral4 import Mistral4RMSNorm

from halo.model_loading.liger import family_specs
from halo.model_loading.liger.family_specs import MISTRAL4_NATIVE_RMSNORM_ENV, mistral4_rms_norm_kernel
from halo.model_loading.liger.fused_modules import apply_fused_modules, apply_fused_modules_to_model
from tests.common.repo import REPO_ROOT
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model


def _spec_kernel_in_a_fresh_process(value: str | None, argv: list[str] | None = None) -> str:
    """The Mistral 4 spec's ``rms_norm_kernel`` as a process importing the module with the switch at ``value``, its
    ``sys.argv`` set to ``argv`` when given (the shape the entry's launch leaves in the process)."""
    env = {key: item for key, item in os.environ.items() if key != MISTRAL4_NATIVE_RMSNORM_ENV}
    if value is not None:
        env[MISTRAL4_NATIVE_RMSNORM_ENV] = value
    prologue = "" if argv is None else f"import sys; sys.argv = {argv!r};"
    code = (
        f"{prologue}"
        "from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS as S;"
        "print(next(s for s in S if 'mistral4' in s.model_types).rms_norm_kernel)"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=True, timeout=300
    )
    return done.stdout.strip().splitlines()[-1]


# ``""`` takes the default: ``env_flag`` reads a blank value as unset, which compose's ``${HALO_FOO:-}`` exports.
@pytest.mark.parametrize(
    ("value", "kernel"),
    [(None, "native"), ("", "native"), ("0", "liger"), ("off", "liger"), ("1", "native"), ("true", "native")],
)
def test_the_spec_takes_the_native_norm_unless_the_switch_is_off(value, kernel):
    assert _spec_kernel_in_a_fresh_process(value) == kernel


def test_the_sft_entry_resolves_liger_and_the_offline_entry_native():
    """The judged rows run their entries in process through ``scripts/benchmarks/reference/recording.py``, which
    imports this module before the entry's first line, so the entry's path rides ``sys.argv``: the SFT row — judged
    on the base's loss bands with no kit pair — builds the bit-equal Liger norm on both launch shapes, the offline
    GRPO row keeps the native one, and an explicit ``1`` still wins on the SFT path."""
    recording = str(REPO_ROOT / "scripts/benchmarks/reference/recording.py")
    wrapped = [recording, "scripts/training/sft.py", "row.yaml"]
    direct = [str(REPO_ROOT / "scripts/training/sft.py"), "row.yaml"]
    offline = [recording, "scripts/training/grpo/offline.py", "row.yaml"]
    assert _spec_kernel_in_a_fresh_process(None, argv=wrapped) == "liger"
    assert _spec_kernel_in_a_fresh_process(None, argv=direct) == "liger"
    assert _spec_kernel_in_a_fresh_process(None, argv=offline) == "native"
    assert _spec_kernel_in_a_fresh_process("1", argv=wrapped) == "native"


def test_the_default_spec_is_the_native_one():
    """The suite runs with the switch unset, so the shipped spec must be the one every other family test reads."""
    assert MISTRAL4_NATIVE_RMSNORM_ENV not in os.environ
    spec = next(s for s in family_specs.LIGER_FAMILY_SPECS if "mistral4" in s.model_types)
    assert spec.rms_norm_kernel == "native"
    assert spec.rms_norm == ("Mistral4RMSNorm",)


def test_the_default_is_loud_and_switching_off_is_silent(monkeypatch, caplog):
    monkeypatch.delenv(MISTRAL4_NATIVE_RMSNORM_ENV, raising=False)
    with caplog.at_level(logging.WARNING, logger=family_specs.logger.name):
        assert mistral4_rms_norm_kernel() == "native"
    assert len(caplog.records) == 1
    assert MISTRAL4_NATIVE_RMSNORM_ENV in caplog.text and "F.rms_norm" in caplog.text
    caplog.clear()
    monkeypatch.setenv(MISTRAL4_NATIVE_RMSNORM_ENV, "0")
    with caplog.at_level(logging.WARNING, logger=family_specs.logger.name):
        assert mistral4_rms_norm_kernel() == "liger"
    assert not caplog.records


def test_a_torch_without_the_fused_norm_keeps_liger_and_says_so(monkeypatch, caplog):
    monkeypatch.setenv(MISTRAL4_NATIVE_RMSNORM_ENV, "1")
    monkeypatch.delattr(torch.nn.functional, "rms_norm")
    with caplog.at_level(logging.WARNING, logger=family_specs.logger.name):
        assert mistral4_rms_norm_kernel() == "liger"
    assert len(caplog.records) == 1 and "keeps Liger" in caplog.text


def _native_spec():
    spec = next(s for s in family_specs.LIGER_FAMILY_SPECS if "mistral4" in s.model_types)
    return dataclasses.replace(spec, rms_norm_kernel="native")


def test_the_applier_installs_the_native_norm_for_mistral4_in_llama_mode():
    spec = _native_spec()
    assert spec.rms_norm_casting_mode == "llama" and not spec.rms_norm_offset
    module = importlib.import_module(spec.modeling_module)
    staged = SimpleNamespace(__name__=module.__name__, Mistral4RMSNorm=module.Mistral4RMSNorm)
    apply_fused_modules(staged, spec, {"rms_norm": True})
    torch.manual_seed(0)
    eager = Mistral4RMSNorm(96, eps=1e-6).to(torch.bfloat16)
    installed = staged.Mistral4RMSNorm(96, eps=1e-6).to(torch.bfloat16)
    assert type(installed) is not Mistral4RMSNorm
    with torch.no_grad():
        eager.weight.uniform_(0.3, 3.0)
        installed.weight.copy_(eager.weight)
    x = (torch.randn(64, 96) * 3).to(torch.bfloat16)
    grad = torch.randn(64, 96).to(torch.bfloat16)
    x_eager, x_native = x.clone().requires_grad_(), x.clone().requires_grad_()
    out_eager, out_native = eager(x_eager), installed(x_native)
    out_eager.backward(grad)
    out_native.backward(grad)
    assert out_native.dtype == out_eager.dtype == torch.bfloat16
    # One bf16 ulp is a relative 2^-7: no element may be further from the eager norm than that.
    torch.testing.assert_close(out_native.float(), out_eager.float(), rtol=2**-7, atol=1e-3)
    torch.testing.assert_close(x_native.grad.float(), x_eager.grad.float(), rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(installed.weight.grad.float(), eager.weight.grad.float(), rtol=3e-2, atol=3e-1)
    assert (out_native != out_eager).float().mean().item() < 0.05, (
        "native and eager disagree on more than 5% of outputs"
    )


def test_a_built_mistral4_model_runs_every_norm_native_and_keeps_its_logits():
    """Every ``Mistral4RMSNorm`` of a tiny model is rebound, and its logits stay within bf16 rounding of eager."""
    torch.manual_seed(0)
    eager = tiny_family_model(TINY_MOE_FAMILIES["mistral4"], overrides={}).to(torch.bfloat16).eval()
    patched = tiny_family_model(TINY_MOE_FAMILIES["mistral4"], overrides={}).to(torch.bfloat16).eval()
    patched.load_state_dict(eager.state_dict())
    apply_fused_modules_to_model(patched, _native_spec(), {"rms_norm": True})
    norms = [m for m in patched.modules() if type(m).__name__ == "Mistral4RMSNorm"]
    assert norms and all(m.forward.func.__name__ == "native_rms_norm_forward" for m in norms)
    ids = torch.randint(0, eager.config.vocab_size, (2, 16))
    with torch.no_grad():
        want, got = eager(input_ids=ids).logits.float(), patched(input_ids=ids).logits.float()
    assert got.dtype == want.dtype and got.shape == want.shape
    scale = want.abs().max().item()
    assert (got - want).abs().max().item() <= 0.05 * scale


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
