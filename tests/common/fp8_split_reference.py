"""The outlier split's two launches read against torch: the column abs-max kernel against ``abs().amax(0)``, and the
masked cast against the unmasked one. Runs on whatever device Triton runs, on CPU with ``TRITON_INTERPRET=1`` set before
Triton is imported. The interpreter's FP8 conversion rounds differently from torch's, so the cast is compared to itself
and never to an eager one. :func:`delayed_findings` reads the delayed split's launches against their torch twins, which
are exact (no FP8 rounding is compared)."""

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


_WIDTHS = (9, 33, 130, 257)


def delayed_findings() -> list[str]:
    """The choice launch against the stable sort it replaces, and the split cast against its eager twin."""
    fp8_cast.fused_casts = lambda x: True  # type: ignore[assignment]
    findings = []
    generator = torch.Generator().manual_seed(1)
    for width in _WIDTHS:
        count = max(1, min(8, width - 1))
        columns = torch.rand(2, width, generator=generator)
        columns[:, : width // 3] = 1.0  # equal scores, so the first of them must win
        fused, eager = columns.clone(), columns.clone()
        got = fp8_cast.take_outliers(fused, count, fused=True)
        want = fp8_cast.take_outliers(eager, count, fused=False)
        for name, a, b in zip(("slots", "index", "rest"), got, want, strict=True):
            if not torch.equal(a, b):
                findings.append(f"{name} of the choice differs at width {width}")
        if fused.any():
            findings.append(f"the choice did not clear its columns at width {width}")
        slots, index, _ = want
        for rows in (1, 7, 130):
            x = (
                torch.randn(rows, width, generator=generator) * torch.exp(torch.randn(1, width, generator=generator))
            ).bfloat16()
            amax = x.abs().amax().float()
            seed = torch.rand(width, generator=generator)
            fused_max, eager_max = seed.clone(), seed.clone()
            row, deq, compact = fp8_cast.cast_split(x, amax, slots, index, fused_max)
            fp8_cast.fused_casts = lambda x: False  # type: ignore[assignment]
            eager_row, eager_deq, eager_compact = fp8_cast.cast_split(x, amax, slots, index, eager_max)
            fp8_cast.fused_casts = lambda x: True  # type: ignore[assignment]
            if not torch.equal(compact, eager_compact):
                findings.append(f"the compact operand differs at {rows}x{width}")
            if not torch.equal(fused_max, eager_max):
                findings.append(f"the column abs-max differs at {rows}x{width}")
            if row[:, index].float().count_nonzero():
                findings.append(f"a chosen column is not zero at {rows}x{width}")
            plain, _, _ = fp8_cast.cast(x, amax, extended=False)
            left = slots < 0
            if not torch.equal(row[:, left].float(), plain[:, left].float()):
                findings.append(f"a left column changed at {rows}x{width}")
    return findings
