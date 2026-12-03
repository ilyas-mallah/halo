"""Inkling 2's fused softcapped SwiGLU against the eager fp32 chain transformers ships: forward and both gradients,
fp32 and bf16, at the 4096-row x 2304-width shapes of the release's experts and the small shapes the interpreter
proved. Saturating, linear and all-zero rows plus a random upstream gradient. The fused form computes the same
``tanh(g/gc)*gc * sigmoid(g) * tanh(u/uc)*uc`` and its analytic backward in fp32, so the only differences are tanh's
rounding, the product order and the bf16 casts, bounded well below what a wrong formula would give."""

import torch

from halo.kernels.softcapped_swiglu import fused_softcapped_swiglu
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err

# bf16: the casts and product order move a value past a rounding boundary in at most a few columns.
_BF16_FWD = 5e-3
_BF16_GRAD = 2e-2
# fp32: the only differences are tanh's rounding and the product order.
_FP32 = 1e-6
# The release's softcaps.
_GATE_SOFTCAP = 4.0
_UP_SOFTCAP = 25.0


def _eager(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    input_dtype = gate.dtype
    gate, up = gate.float(), up.float()
    return (
        torch.tanh(gate / _GATE_SOFTCAP)
        * _GATE_SOFTCAP
        * torch.sigmoid(gate)
        * torch.tanh(up / _UP_SOFTCAP)
        * _UP_SOFTCAP
    ).to(input_dtype)


def _inputs(
    rows: int, width: int, dtype: torch.dtype, device: torch.device, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device=device).manual_seed(seed)
    gate = torch.randn(rows, width, generator=gen, device=device, dtype=dtype)
    up = torch.randn(rows, width, generator=gen, device=device, dtype=dtype)
    # Row 0 saturates both softcaps and the sigmoid; row 1 stays well inside the linear region; row 2 is all zero.
    gate[0] *= 40.0
    up[0] *= 250.0
    gate[1] *= 0.1
    up[1] *= 0.1
    gate[2] = 0
    up[2] = 0
    return gate, up


def _grad(rows: int, width: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    return torch.randn(
        rows, width, generator=torch.Generator(device=device).manual_seed(3), device=device, dtype=dtype
    )


def _bounds(dtype: torch.dtype) -> tuple[float, float]:
    return (_FP32, _FP32) if dtype == torch.float32 else (_BF16_FWD, _BF16_GRAD)


def _check(device: torch.device, dtype: torch.dtype, shape: tuple[int, int]) -> None:
    fwd_tol, grad_tol = _bounds(dtype)
    rows, width = shape
    gate, up = _inputs(rows, width, dtype, device, 0)
    gate, up = gate.requires_grad_(True), up.requires_grad_(True)
    grad = _grad(rows, width, dtype, device)
    out = fused_softcapped_swiglu(gate, up, _GATE_SOFTCAP, _UP_SOFTCAP)
    out.backward(grad)

    reference_gate = gate.detach().clone().requires_grad_(True)
    reference_up = up.detach().clone().requires_grad_(True)
    reference = _eager(reference_gate, reference_up)
    reference.backward(grad.detach().clone())

    assert fro_rel_err(out.detach(), reference.detach()) <= fwd_tol
    assert fro_rel_err(gate.grad, reference_gate.grad) <= grad_tol
    assert fro_rel_err(up.grad, reference_up.grad) <= grad_tol


@gpu_test_main(exact_world_size=1, prefix="inkling2_softcapped_swiglu")
def run(ctx):
    device = ctx.device
    checks: dict[str, bool] = {}
    for dtype, label in ((torch.float32, "fp32"), (torch.bfloat16, "bf16")):
        for shape in ((7, 16), (128, 1024), (4096, 2304), (128, 7)):
            record_check(
                checks,
                f"{label}_{shape[0]}x{shape[1]}",
                lambda d=dtype, s=shape: _check(device, d, s),
            )
    return {"checks": checks}


if __name__ == "__main__":
    run()
