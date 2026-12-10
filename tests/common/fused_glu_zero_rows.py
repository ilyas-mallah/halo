"""The GLU and weighted-unpermute kernels at 0, 1 and 3 rows against their eager sums. Run with ``TRITON_INTERPRET=1``
set before Triton is imported."""

import torch

from halo.kernels import fused_glu, moe_permute
from halo.kernels.fused_glu import GluCombine

ROWS = (0, 1, 3)
WIDTHS = ((64, 4), (2880, 32))
TOP_K = 4
TOLERANCE = 3e-2


def _relative_error(got: torch.Tensor, want: torch.Tensor) -> float:
    """An empty pair differs by nothing; ``max()`` of an empty tensor raises."""
    if want.numel() == 0:
        return 0.0 if got.shape == want.shape else float("inf")
    norm = want.float().norm()
    diff = (got.float() - want.float()).norm()
    return float(diff / norm) if norm > 0 else float(got.float().abs().max())


def _glu_findings(rows: int, width: int, experts: int) -> list[str]:
    dtype, combine = torch.bfloat16, GluCombine.gptoss(1.702, 7.0)
    draw = lambda *shape: torch.randn(*shape).to(dtype).requires_grad_()  # noqa: E731
    gate, up, gate_bias, up_bias = draw(rows, width), draw(rows, width), draw(experts, width), draw(experts, width)
    expert_ids = torch.randint(0, experts, (rows,))
    out = fused_glu._FusedGLU.apply(gate, up, combine, gate_bias, up_bias, expert_ids)
    grad = torch.randn_like(out)
    out.backward(grad)
    got = (out.detach(), gate.grad, up.grad, gate_bias.grad, up_bias.grad)

    leaves = [t.detach().clone().requires_grad_() for t in (gate, up, gate_bias, up_bias)]
    gather = moe_permute.MoEExpertBiasGather.apply
    ref = combine._eager(leaves[0] + gather(leaves[2], expert_ids), leaves[1] + gather(leaves[3], expert_ids))
    ref.backward(grad)
    want = (ref.detach(), leaves[0].grad, leaves[1].grad, leaves[2].grad, leaves[3].grad)
    errors = [_relative_error(g, w) for g, w in zip(got, want, strict=True)]
    return [f"glu_bias rows={rows} w={width}: {errors}"] if max(errors) > TOLERANCE else []


def _unpermute_findings(rows: int, width: int, experts: int) -> list[str]:
    """The weighted unpermute's kernels, called past their CUDA branch, with the bias folded."""
    dtype, n_sorted = torch.bfloat16, rows * TOP_K
    sorted_token_idx = torch.arange(rows).repeat_interleave(TOP_K)
    inv_map = moe_permute.build_inv_map(sorted_token_idx, rows, TOP_K)
    expert_out, bias = torch.randn(n_sorted, width).to(dtype), torch.randn(experts, width).to(dtype)
    weights, expert_ids = torch.rand(n_sorted).to(dtype), torch.randint(0, experts, (n_sorted,))
    out = moe_permute._gather_reduce(expert_out, inv_map, weights, bias, expert_ids)
    want = moe_permute.padded_gather_reduce(expert_out + bias.index_select(0, expert_ids), inv_map, weights)
    grad = torch.randn(rows, width).to(dtype)
    grad_expert, grad_weights = moe_permute._weighted_unpermute_backward(
        grad, expert_out, weights, sorted_token_idx, True, bias, expert_ids
    )
    errors = [
        _relative_error(out, want),
        float("inf") if grad_expert.shape != expert_out.shape or grad_weights.shape != weights.shape else 0.0,
    ]
    return [f"unpermute rows={rows} w={width}: {errors}"] if max(errors) > TOLERANCE else []


def zero_row_findings() -> list[str]:
    torch.manual_seed(0)
    findings: list[str] = []
    for rows in ROWS:
        for width, experts in WIDTHS:
            # The interpreter cannot run the gather kernel on a populated row (a numpy scalar conversion), which the
            # GPU tests cover; at zero rows it is never launched, and that is what this pins.
            for check in (_glu_findings, *((_unpermute_findings,) if rows == 0 else ())):
                try:
                    findings += check(rows, width, experts)
                except Exception as error:  # noqa: BLE001 - every raise is a finding
                    findings.append(f"{check.__name__} rows={rows} w={width}: {type(error).__name__}: {error}"[:300])
    return findings
