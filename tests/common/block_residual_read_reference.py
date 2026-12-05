"""Inkling 2's few-query block residual read (``halo/kernels/block_residual_read.py``) under Triton's interpreter on CPU,
against upstream's chain evaluated in fp64: the forward, the block, partial and query gradients at one to four queries,
from no finished block to the full stack, odd widths, bf16 and mixed-dtype states, and a position count that fills no
group. Imported only by a process that set ``TRITON_INTERPRET=1`` before ``halo.kernels.block_residual_read``."""

from __future__ import annotations

import math

import torch

from halo.kernels import block_residual_read
from halo.kernels.block_residual_read import fused_block_residual_read

# The GPU test's bounds: fp32 reduction order only, and bf16 gradients stored back into bf16 leaves.
FP32 = 1e-6
BF16_GRAD = 2e-2
# (positions, finished blocks, hidden, queries). Positions 5 and 7 fill no backward group of two; 0 blocks is the
# partial-only softmax; 8 blocks takes the 16-slot tile; 33 and 130 are odd widths over one and two feature tiles.
SHAPES = (
    (1, 0, 64, 1),
    (3, 1, 32, 1),
    (5, 4, 64, 1),
    (7, 8, 128, 1),
    (4, 3, 33, 1),
    (3, 2, 130, 1),
    (5, 3, 64, 3),
    (4, 8, 130, 4),
    (6, 2, 33, 2),
)


def _reference(block_states: torch.Tensor, partial: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
    """The eager chain in fp64, ``[positions, queries, hidden]``."""
    stacked = torch.cat([block_states.double(), partial.double().unsqueeze(-2)], dim=-2)
    hidden = stacked.shape[-1]
    normed = stacked * torch.rsqrt(stacked.square().mean(-1, keepdim=True) + 1e-6)
    queries = query.double().view(-1, hidden)
    weights = (normed @ queries.T * hidden**-0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ normed


def _rel_err(actual: torch.Tensor, reference: torch.Tensor) -> float:
    """Relative Frobenius error; a non-finite actual is an infinite error and an all-zero reference reads as zero error
    when the actual is zero too."""
    if not torch.isfinite(actual).all():
        return math.inf
    numerator = (actual.double() - reference.double()).norm().item()
    denominator = reference.double().norm().item()
    return numerator / denominator if denominator > 0 else (0.0 if numerator == 0 else math.inf)


def _differences(label: str, bound: float, pairs: tuple[tuple[str, torch.Tensor, torch.Tensor], ...]) -> list[str]:
    return [
        f"{label}: {name} differs from the eager chain by {error:.2e} (bound {bound:.0e})"
        for name, actual, reference in pairs
        if (error := _rel_err(actual, reference)) > bound
    ]


def _label(positions: int, blocks: int, hidden: int, queries: int, tag: str = "") -> str:
    return f"{positions}x{blocks}x{hidden} q{queries}{tag}"


def _inputs(positions, blocks, hidden, queries, seed, block_dtype=torch.float32, partial_dtype=torch.float32):
    generator = torch.Generator().manual_seed(seed)
    return (
        torch.randn(positions, blocks, hidden, generator=generator).to(block_dtype),
        torch.randn(positions, hidden, generator=generator).to(partial_dtype),
        torch.randn(queries, hidden, generator=generator),
    )


def _run(positions, blocks, hidden, queries, block_dtype=torch.float32, partial_dtype=torch.float32):
    """The fused read and the fp64 reference, each with its forward and its three gradients."""
    block_states, partial, query = _inputs(positions, blocks, hidden, queries, 11, block_dtype, partial_dtype)
    generator = torch.Generator().manual_seed(12)
    grad = torch.randn(positions, queries, hidden, generator=generator)

    got_leaves = [tensor.clone().requires_grad_(True) for tensor in (block_states, partial, query)]
    got = fused_block_residual_read(*got_leaves)
    got_grads = torch.autograd.grad(got, got_leaves, grad)

    ref_leaves = [tensor.clone().double().requires_grad_(True) for tensor in (block_states, partial, query)]
    reference = _reference(*ref_leaves)
    ref_grads = torch.autograd.grad(reference, ref_leaves, grad.double())
    return got, got_grads, reference, ref_grads


def forward_findings(positions: int, blocks: int, hidden: int, queries: int) -> list[str]:
    """Empty when the forward matches the fp64 chain within ``FP32``."""
    got, _, reference, _ = _run(positions, blocks, hidden, queries)
    return _differences(_label(positions, blocks, hidden, queries), FP32, (("forward", got, reference),))


def gradient_findings(positions: int, blocks: int, hidden: int, queries: int) -> list[str]:
    """Empty when the block, partial and query gradients match the fp64 chain within ``FP32``."""
    _, got, _, ref = _run(positions, blocks, hidden, queries)
    return _differences(
        _label(positions, blocks, hidden, queries),
        FP32,
        (("block gradient", got[0], ref[0]), ("partial gradient", got[1], ref[1]), ("query gradient", got[2], ref[2])),
    )


def low_precision_findings() -> list[str]:
    """bf16 states, and bf16 blocks over an fp32 partial state as the model feeds them: the forward stays inside
    ``FP32`` of the fp64 chain on the same rounded inputs, the gradients land in the leaves' dtypes inside ``BF16_GRAD``."""
    findings = []
    for block_dtype, partial_dtype in ((torch.bfloat16, torch.bfloat16), (torch.bfloat16, torch.float32)):
        positions, blocks, hidden, queries = 5, 4, 64, 1
        label = _label(positions, blocks, hidden, queries, f" {block_dtype}/{partial_dtype}".replace("torch.", ""))
        got, got_grads, reference, ref_grads = _run(positions, blocks, hidden, queries, block_dtype, partial_dtype)
        findings += _differences(
            label, FP32, (("forward", got, reference), ("query gradient", got_grads[2], ref_grads[2]))
        )
        findings += _differences(
            label,
            BF16_GRAD,
            (("block gradient", got_grads[0], ref_grads[0]), ("partial gradient", got_grads[1], ref_grads[1])),
        )
        for name, grad, dtype in (("block", got_grads[0], block_dtype), ("partial", got_grads[1], partial_dtype)):
            if grad.dtype != dtype:
                findings.append(f"{label}: {name} gradient is {grad.dtype}, the leaf is {dtype}")
    return findings


def single_slot_findings() -> list[str]:
    """With no finished block the softmax is one, so the read is the normed partial state and its gradient is the norm's
    backward alone: ``dx = r g - r^3 (g . x) x / hidden``, the closed form's degenerate case."""
    positions, hidden = 4, 64
    _, partial, query = _inputs(positions, 0, hidden, 1, 3)
    grad = torch.randn(positions, 1, hidden, generator=torch.Generator().manual_seed(4))
    leaves = [partial.clone().requires_grad_(True), query.clone().requires_grad_(True)]
    out = fused_block_residual_read(torch.zeros(positions, 0, hidden), leaves[0], leaves[1])
    dpartial, dquery = torch.autograd.grad(out, leaves, grad)
    x = partial.double()
    rstd = torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
    g = grad[:, 0].double()
    expected = rstd * g - rstd**3 * (g * x).sum(-1, keepdim=True) * x / hidden
    return _differences(
        "single slot",
        FP32,
        (
            ("forward", out[:, 0], x * rstd),
            ("partial gradient", dpartial, expected),
            ("query gradient", dquery, torch.zeros(1, hidden)),
        ),
    )


def tail_findings() -> list[str]:
    """Positions that fill no backward group, read from views of buffers whose tail is NaN: a read or write past the
    last position shows as a non-finite or wrong value."""
    positions, blocks, hidden, queries = 7, 3, 64, 1
    padding = block_residual_read._BACKWARD_TOKENS * 2
    block_states, partial, query = _inputs(positions, blocks, hidden, queries, 5)

    def nan_tailed(tensor):
        padded = torch.full((positions + padding, *tensor.shape[1:]), math.nan)
        padded[:positions] = tensor
        return padded[:positions]

    leaves = [nan_tailed(block_states).requires_grad_(True), nan_tailed(partial).requires_grad_(True)]
    leaves.append(query.clone().requires_grad_(True))
    grad = torch.randn(positions, queries, hidden, generator=torch.Generator().manual_seed(6))
    got = fused_block_residual_read(*leaves)
    got_grads = torch.autograd.grad(got, leaves, grad)
    ref_leaves = [tensor.detach().clone().double().requires_grad_(True) for tensor in (block_states, partial, query)]
    reference = _reference(*ref_leaves)
    ref_grads = torch.autograd.grad(reference, ref_leaves, grad.double())
    return _differences(
        "nan tail",
        FP32,
        (
            ("forward", got, reference),
            ("block gradient", got_grads[0], ref_grads[0]),
            ("partial gradient", got_grads[1], ref_grads[1]),
            ("query gradient", got_grads[2], ref_grads[2]),
        ),
    )


def repeat_findings() -> list[str]:
    """The query gradient is bitwise the same on a second run: groups write their own staged rows and the sum runs in a
    fixed order, so no atomic reorders it."""
    positions, blocks, hidden, queries = 9, 3, 64, 2
    block_states, partial, query = _inputs(positions, blocks, hidden, queries, 7)
    grad = torch.randn(positions, queries, hidden, generator=torch.Generator().manual_seed(8))
    results = []
    for _ in range(2):
        leaves = [tensor.clone().requires_grad_(True) for tensor in (block_states, partial, query)]
        results.append(torch.autograd.grad(fused_block_residual_read(*leaves), leaves, grad))
    return [
        f"repeat: {name} gradient changed between two runs"
        for name, first, second in zip(("block", "partial", "query"), *results, strict=True)
        if not torch.equal(first, second)
    ]


def one_row_query_findings() -> list[str]:
    """A one query read stores its query as ``[hidden]``; the kernel reads it as one row and returns the gradient in
    the same ``[hidden]`` shape."""
    positions, blocks, hidden = 3, 2, 64
    block_states, partial, query = _inputs(positions, blocks, hidden, 1, 9)
    row = query[0].clone().requires_grad_(True)
    out = fused_block_residual_read(block_states, partial, row)
    (dquery,) = torch.autograd.grad(out.sum(), (row,))
    reference_query = query.clone().double().requires_grad_(True)
    (expected,) = torch.autograd.grad(_reference(block_states, partial, reference_query).sum(), (reference_query,))
    findings = _differences("one row query", FP32, (("query gradient", dquery, expected[0]),))
    if dquery.shape != row.shape:
        findings.append(f"one row query: gradient has shape {tuple(dquery.shape)}, the query {tuple(row.shape)}")
    return findings


def control_findings() -> list[str]:
    """The comparison on a backward that drops the norm's mean shift (``gamma``): the block and partial gradients are
    each caught by name."""
    positions, blocks, hidden, queries = 4, 3, 64, 1
    block_states, partial, query = _inputs(positions, blocks, hidden, queries, 11)
    grad = torch.randn(positions, queries, hidden, generator=torch.Generator().manual_seed(12))
    leaves = [tensor.clone().requires_grad_(True) for tensor in (block_states, partial, query)]
    out = fused_block_residual_read(*leaves)
    block_grad, partial_grad, _ = torch.autograd.grad(out, leaves, grad)

    stacked = torch.cat([block_states, partial.unsqueeze(-2)], dim=-2).double()
    rstd = torch.rsqrt(stacked.square().mean(-1, keepdim=True) + 1e-6)
    normed = stacked * rstd
    scale = hidden**-0.5
    weights = (normed @ query.double().T * scale).softmax(dim=-2)
    upstream = grad.double()
    projected = (normed.unsqueeze(-2) * upstream.unsqueeze(-3)).sum(-1)
    dlogits = weights * (projected - (weights * projected).sum(1, keepdim=True))
    wrong = rstd * (
        (weights.unsqueeze(-1) * upstream.unsqueeze(-3)).sum(-2)
        + (dlogits * scale).unsqueeze(-1).mul(query.double()).sum(-2)
    )
    return _differences(
        "control",
        FP32,
        (("block gradient", block_grad, wrong[:, :blocks]), ("partial gradient", partial_grad, wrong[:, blocks])),
    )
