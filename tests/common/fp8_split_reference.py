"""The outlier split's two launches read against torch: the column abs-max kernel against ``abs().amax(0)``, and the
masked cast against the unmasked one. Runs on whatever device Triton runs, on CPU with ``TRITON_INTERPRET=1`` set before
Triton is imported. The interpreter's FP8 conversion rounds differently from torch's, so the cast is compared to itself
and never to an eager one."""

import torch

from halo.kernels.lowp import fp8_cast

_SHAPES = ((1, 5), (7, 33), (130, 70), (300, 257))


def split_findings() -> list[str]:
    fp8_cast.fused_casts = lambda x: True  # type: ignore[assignment]
    findings = []
    generator = torch.Generator().manual_seed(0)
    for rows, cols in _SHAPES:
        x = (
            torch.randn(rows, cols, generator=generator) * torch.exp(torch.randn(1, cols, generator=generator))
        ).bfloat16()
        if not torch.equal(fp8_cast.column_amax(x), x.abs().amax(dim=0).float()):
            findings.append(f"column abs-max differs at {rows}x{cols}")
        keep = (torch.rand(cols, generator=generator) > 0.2).float()
        amax = x.abs().amax().float()
        masked, masked_t, _ = fp8_cast.cast(x, amax, keep=keep)
        plain, plain_t, _ = fp8_cast.cast(x, amax)
        dropped = keep == 0
        if masked[:, dropped].float().count_nonzero() or masked_t[dropped].float().count_nonzero():
            findings.append(f"a dropped column is not zero at {rows}x{cols}")
        if not torch.equal(masked[:, ~dropped].float(), plain[:, ~dropped].float()):
            findings.append(f"a kept column changed at {rows}x{cols}")
        if not torch.equal(masked_t[~dropped].float(), plain_t[~dropped].float()):
            findings.append(f"a kept transposed column changed at {rows}x{cols}")
    return findings
