"""The GLU kernels read and write the interleaved ``[g0, u0, g1, u1, ...]`` layout of the quack path in place (column
stride 2): the launch over the strided halves against the launch over contiguous copies, bit for bit. Run with
``TRITON_INTERPRET=1`` set before Triton is imported."""

import torch

from halo.kernels import fused_glu
from halo.kernels.fused_glu import GluCombine
from tests.common.expert_bias_fold_reference import nearest_bf16_casts

ROWS, WIDTH = 37, 1100
COMBINES = {"gptoss": GluCombine.gptoss(1.702, 7.0), "clamped_silu": GluCombine.clamped_silu(7.0)}


def interleaved_mismatches() -> list[str]:
    found = []
    with nearest_bf16_casts():
        for seed, (name, combine) in enumerate(COMBINES.items()):
            generator = torch.Generator().manual_seed(seed)
            gate, up = (torch.randn(ROWS, WIDTH, generator=generator).mul(3).to(torch.bfloat16) for _ in range(2))
            grad = torch.randn(ROWS, WIDTH, generator=generator).to(torch.bfloat16)
            packed = torch.stack([gate, up], dim=-1).reshape(ROWS, 2 * WIDTH)
            out = fused_glu._glu_forward(packed[:, 0::2], packed[:, 1::2], combine, col_stride=2)
            if not torch.equal(out, fused_glu._glu_forward(gate, up, combine)):
                found.append(f"{name} forward")
            dgate, dup = torch.empty_like(gate), torch.empty_like(up)
            fused_glu._glu_backward(gate, up, grad, dgate, dup, combine)
            packed_grad = torch.empty_like(packed)
            fused_glu._glu_backward(
                packed[:, 0::2],
                packed[:, 1::2],
                grad,
                packed_grad[:, 0::2],
                packed_grad[:, 1::2],
                combine,
                col_stride=2,
            )
            if not (torch.equal(packed_grad[:, 0::2], dgate) and torch.equal(packed_grad[:, 1::2], dup)):
                found.append(f"{name} backward")
    return found
