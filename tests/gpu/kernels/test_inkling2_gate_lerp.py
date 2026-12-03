"""Inkling-2-Mini's fused gate lerp against the eager fp32 mix: forward and four gradients, fp32 and bf16, at the
4096-row x 2304-width shape of the message gate's hidden width and the small shapes the interpreter proved. The mix is
exact in fp32 apart from the add/multiply rounding order, so the difference is the bf16 casts, bounded well below what
a wrong formula would give."""

import torch

from halo.kernels.gate_lerp import fused_gate_lerp
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err

_FP32 = 1e-6
_BF16_FWD = 5e-3
_BF16_GRAD = 2e-2


def _eager(forget: torch.Tensor, gain: torch.Tensor, hidden: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    mixed = (1.0 - forget.float()) * hidden.float() + gain.float() * message.float()
    return mixed.to(hidden.dtype)


def _inputs(rows: int, width: int, dtype: torch.dtype, device: torch.device, seed: int) -> tuple:
    gen = torch.Generator(device=device).manual_seed(seed)
    forget = torch.randn(rows, width, generator=gen, device=device, dtype=dtype)
    gain = torch.randn(rows, width, generator=gen, device=device, dtype=dtype)
    hidden = torch.randn(rows, width, generator=gen, device=device, dtype=dtype)
    message = torch.randn(rows, width, generator=gen, device=device, dtype=dtype)
    # Row 0 saturates the gates; row 1 stays near zero; row 2 is all zero.
    forget[0] *= 8.0
    gain[0] *= 8.0
    forget[1] *= 0.01
    gain[1] *= 0.01
    forget[2] = 0
    gain[2] = 0
    return forget, gain, hidden, message


def _grad(rows: int, width: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    return torch.randn(
        rows, width, generator=torch.Generator(device=device).manual_seed(3), device=device, dtype=dtype
    )


def _bounds(dtype: torch.dtype) -> tuple[float, float]:
    return (_FP32, _FP32) if dtype == torch.float32 else (_BF16_FWD, _BF16_GRAD)


def _check(device: torch.device, dtype: torch.dtype, shape: tuple[int, int]) -> None:
    fwd_tol, grad_tol = _bounds(dtype)
    rows, width = shape
    forget, gain, hidden, message = _inputs(rows, width, dtype, device, 0)
    forget, gain = forget.requires_grad_(True), gain.requires_grad_(True)
    hidden, message = hidden.requires_grad_(True), message.requires_grad_(True)
    grad = _grad(rows, width, dtype, device)
    out = fused_gate_lerp(forget, gain, hidden, message)
    out.backward(grad)

    reference_forget = forget.detach().clone().requires_grad_(True)
    reference_gain = gain.detach().clone().requires_grad_(True)
    reference_hidden = hidden.detach().clone().requires_grad_(True)
    reference_message = message.detach().clone().requires_grad_(True)
    reference = _eager(reference_forget, reference_gain, reference_hidden, reference_message)
    reference.backward(grad.detach().clone())

    assert fro_rel_err(out.detach(), reference.detach()) <= fwd_tol
    assert fro_rel_err(forget.grad, reference_forget.grad) <= grad_tol
    assert fro_rel_err(gain.grad, reference_gain.grad) <= grad_tol
    assert fro_rel_err(hidden.grad, reference_hidden.grad) <= grad_tol
    assert fro_rel_err(message.grad, reference_message.grad) <= grad_tol


@gpu_test_main(exact_world_size=1, prefix="inkling2_gate_lerp")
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
