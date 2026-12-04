"""Inkling-2-Mini's fused gate input against the eager chain (two unweighted norms, the concatenation, the cast into the
projection's dtype): forward and two gradients at fp32 and at bf16 output, on the 4096-row x 2304-width shape of the
message gate and the small shapes the interpreter proved. The forward is exact in fp32 apart from the sum-of-squares
order; the bf16 bounds cover the one cast the fused launch folds upstream's into.
"""

import torch

from halo.kernels.gate_input import fused_message_gate_input
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err

_EPS = 1e-6
_FP32 = 1e-6
_BF16_FWD = 5e-3
_BF16_GRAD = 1e-6


def _eager(hidden_states: torch.Tensor, message: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    def norm(x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + _EPS)

    return torch.cat([norm(hidden_states), norm(message)], dim=-1).to(out_dtype)


def _inputs(rows: int, width: int, device: torch.device, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device=device).manual_seed(seed)
    hidden_states = torch.randn(rows, width, generator=gen, device=device, dtype=torch.float32)
    message = torch.randn(rows, width, generator=gen, device=device, dtype=torch.float32)
    # Row 0 saturates the norm, row 1 stays near zero, row 2 is all zero.
    hidden_states[0] *= 64.0
    message[0] *= 64.0
    hidden_states[1] *= 0.01
    message[1] *= 0.01
    hidden_states[2] = 0
    message[2] = 0
    return hidden_states, message


def _bounds(out_dtype: torch.dtype) -> tuple[float, float]:
    return (_FP32, _FP32) if out_dtype == torch.float32 else (_BF16_FWD, _BF16_GRAD)


def _check(device: torch.device, out_dtype: torch.dtype, shape: tuple[int, int]) -> None:
    fwd_tol, grad_tol = _bounds(out_dtype)
    rows, width = shape
    hidden_states, message = _inputs(rows, width, device, 0)
    fused_hidden = hidden_states.detach().clone().requires_grad_(True)
    fused_message = message.detach().clone().requires_grad_(True)
    grad = torch.randn(
        rows, 2 * width, generator=torch.Generator(device=device).manual_seed(3), device=device, dtype=out_dtype
    )
    out = fused_message_gate_input(fused_hidden, fused_message, _EPS, out_dtype)
    out.backward(grad)

    reference_hidden = hidden_states.detach().clone().requires_grad_(True)
    reference_message = message.detach().clone().requires_grad_(True)
    reference = _eager(reference_hidden, reference_message, out_dtype)
    reference.backward(grad.detach().clone())

    assert out.dtype == out_dtype and out.shape == (rows, 2 * width)
    assert fro_rel_err(out.detach(), reference.detach()) <= fwd_tol
    assert fro_rel_err(fused_hidden.grad, reference_hidden.grad) <= grad_tol
    assert fro_rel_err(fused_message.grad, reference_message.grad) <= grad_tol


@gpu_test_main(exact_world_size=1, prefix="inkling2_gate_input")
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
