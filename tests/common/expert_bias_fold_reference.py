"""The folded expert bias against the eager ``out + bias[eids]`` it replaces, bit for bit, in the GLU and the weighted
unpermute kernels, forward and backward. Run with ``TRITON_INTERPRET=1`` set before Triton is imported; the
interpreter's bf16 cast truncates, so :func:`nearest_bf16_casts` gives it the GPU's round-to-nearest-even."""

from collections.abc import Iterator
from contextlib import contextmanager
from unittest import mock

import numpy as np
import torch
import triton.language as tl
from triton.runtime import interpreter

from halo.kernels import fused_glu, moe_permute
from halo.kernels.fused_glu import GluCombine
from halo.kernels.moe_permute import MoEExpertBiasGather, build_inv_map, expert_bias_grad
from tests.common.triton_launch_keys import moved_arguments, recorded_launch_keys

ROWS, WIDTH, EXPERTS, TOKENS, TOP_K = 37, 1100, 3, 11, 4
# tanh-GELU calls libdevice, which the interpreter lacks; the fold touches only the halves the combine reads.
COMBINES = {"gptoss": GluCombine.gptoss(1.702, 7.0), "silu": GluCombine.silu()}
DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}
# Runtime row counts against the warm-up's: 1, a multiple of 16 and neither, as Triton classes an integer.
WARM_ROWS, RUN_ROWS = 64, (1, 17, 48, 1025)


@contextmanager
def nearest_bf16_casts() -> Iterator[None]:
    convert = interpreter._convert_float

    def nearest(data, input_dtype, output_dtype, rounding_mode):
        if input_dtype == tl.float32 and output_dtype == tl.bfloat16:
            rounded = torch.from_numpy(np.ascontiguousarray(data).view(np.float32)).to(torch.bfloat16)
            return rounded.view(torch.int16).numpy().view(np.uint16)
        return convert(data, input_dtype, output_dtype, rounding_mode)

    with mock.patch.object(interpreter, "_convert_float", nearest):
        yield


def _operands(dtype: torch.dtype, seed: int) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)

    def draw(*shape: int, scale: float = 3.0) -> torch.Tensor:
        return (torch.randn(*shape, generator=generator) * scale).to(dtype)

    return {
        "gate": draw(ROWS, WIDTH),
        "up": draw(ROWS, WIDTH),
        "gate_bias": draw(EXPERTS, WIDTH),
        "up_bias": draw(EXPERTS, WIDTH),
        "expert_ids": torch.randint(0, EXPERTS, (ROWS,), generator=generator),
        "grad": draw(ROWS, WIDTH, scale=1.0),
        "weights": torch.rand(ROWS, generator=generator).to(dtype),
        "token_grad": draw(TOKENS, WIDTH, scale=1.0),
    }


def _mismatches(label: str, eager: dict[str, torch.Tensor], folded: dict[str, torch.Tensor]) -> list[str]:
    return [f"{label} {name}" for name in eager if not torch.equal(eager[name], folded[name])]


def _glu_run(combine: GluCombine, ops: dict[str, torch.Tensor], fold: bool) -> dict[str, torch.Tensor]:
    gate, up, gate_bias, up_bias = (
        ops[name].clone().requires_grad_(True) for name in ("gate", "up", "gate_bias", "up_bias")
    )
    eids = ops["expert_ids"]
    if fold:
        out = fused_glu._FusedGLU.apply(gate, up, combine, gate_bias, up_bias, eids)
    else:
        biased = (gate + MoEExpertBiasGather.apply(gate_bias, eids), up + MoEExpertBiasGather.apply(up_bias, eids))
        out = fused_glu._FusedGLU.apply(*biased, combine)
    out.backward(ops["grad"])
    return {"out": out, "gate": gate.grad, "up": up.grad, "gate_bias": gate_bias.grad, "up_bias": up_bias.grad}


def _unpermute_run(ops: dict[str, torch.Tensor], fold: bool) -> dict[str, torch.Tensor]:
    expert_out, bias, eids, weights = ops["gate"], ops["gate_bias"], ops["expert_ids"], ops["weights"]
    sorted_token_idx = torch.arange(ROWS) % TOKENS
    inv_map = build_inv_map(sorted_token_idx, TOKENS, TOP_K)
    folded = (bias, eids) if fold else ()
    rows = expert_out if fold else expert_out + bias.index_select(0, eids)
    out = moe_permute._gather_reduce(rows, inv_map, weights, *folded)
    grad_expert, grad_weights = moe_permute._weighted_unpermute_backward(
        ops["token_grad"], rows, weights, sorted_token_idx, True, *folded
    )
    return {
        "out": out,
        "grad_expert": grad_expert,
        "grad_weights": grad_weights,
        "bias": expert_bias_grad(grad_expert, eids, EXPERTS),
    }


def fold_mismatches() -> list[str]:
    """Every output and gradient the fold changes hands for, in bf16 and fp32, over every combine."""
    found = []
    with nearest_bf16_casts():
        for dtype_name, dtype in DTYPES.items():
            for seed, (combine_name, combine) in enumerate(COMBINES.items()):
                ops = _operands(dtype, seed)
                label = f"glu {combine_name} {dtype_name}"
                found += _mismatches(label, _glu_run(combine, ops, False), _glu_run(combine, ops, True))
            ops = _operands(dtype, len(COMBINES))
            found += _mismatches(f"unpermute {dtype_name}", _unpermute_run(ops, False), _unpermute_run(ops, True))
    return found


def _unrounded_bias(vals, bias_row_ptr, cols, mask):
    return vals + tl.load(bias_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)


def control_findings() -> list[str]:
    """The check fails a fold that keeps the sum in fp32, which is what the fold has to round away."""
    with mock.patch.object(fused_glu, "add_expert_bias", _unrounded_bias):
        with mock.patch.object(moe_permute, "add_expert_bias", _unrounded_bias):
            found = fold_mismatches()
    caught = {finding.split(" ")[0] for finding in found if " bf16 " in f" {finding} "}
    return [] if caught == {"glu", "unpermute"} and not any("fp32" in f for f in found) else [f"control: {found}"]


def launch_key_findings() -> list[str]:
    """Each folded kernel binds the binary its warm-up row count bound, at every runtime row count."""
    kernels = (
        fused_glu._glu_fwd_kernel,
        fused_glu._glu_bwd_kernel,
        moe_permute._gather_reduce_kernel,
        moe_permute._weighted_unpermute_bwd_kernel,
    )
    keys: dict[int, dict[str, tuple]] = {}
    for rows in (WARM_ROWS, *RUN_ROWS):
        generator = torch.Generator().manual_seed(rows)
        gate, up = (torch.randn(rows, WIDTH, generator=generator).to(torch.bfloat16) for _ in range(2))
        bias = torch.randn(EXPERTS, WIDTH, generator=generator).to(torch.bfloat16)
        eids = torch.randint(0, EXPERTS, (rows,), generator=generator)
        weights = torch.rand(rows, generator=generator).to(torch.bfloat16)
        tokens = -(-rows // TOP_K)
        sorted_token_idx = torch.arange(rows) % tokens
        inv_map = build_inv_map(sorted_token_idx, tokens, TOP_K)
        with recorded_launch_keys(kernels) as launches:
            fused_glu._FusedGLU.apply(
                gate.requires_grad_(True), up.requires_grad_(True), COMBINES["gptoss"], bias, bias, eids
            ).sum().backward()
            moe_permute._gather_reduce(gate.detach(), inv_map, weights, bias, eids)
            moe_permute._weighted_unpermute_backward(
                torch.randn(tokens, WIDTH).to(torch.bfloat16),
                gate.detach(),
                weights,
                sorted_token_idx,
                True,
                bias,
                eids,
            )
        keys[rows] = {name: (names, key) for name, names, key in launches}
    warm = keys.pop(WARM_ROWS)
    return [
        f"{name} at {rows} rows: {moved_arguments(*warm[name], key)}"
        for rows, launched in keys.items()
        for name, (names, key) in launched.items()
        if key != warm[name][1]
    ]
