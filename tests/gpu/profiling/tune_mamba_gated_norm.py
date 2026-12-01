#!/usr/bin/env python
"""Launch shapes of the fused Mamba epilogue (rows per tile, programs per SM, warps): ms per forward and backward at
Lightning's width, to pick the constants of ``halo/kernels/mamba2_gated_norm.py``."""

import argparse
import itertools

import torch

import halo.kernels.mamba2_gated_norm as kernel

_HEADS, _HEAD_DIM, _GROUP = 64, 64, 512


def _ms(run, calls=20):
    for _ in range(3):
        run()
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(calls):
        run()
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop) / calls


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=16384)
    args = parser.parse_args()
    device = torch.device("cuda")
    bf = {"device": device, "dtype": torch.bfloat16}
    scan, x, gate = (torch.randn(1, args.tokens, _HEADS, _HEAD_DIM, **bf) for _ in range(2)), None, None
    scan, x = scan
    gate = torch.randn(1, args.tokens, 4096, **bf)
    weight, scale = torch.ones(4096, **bf), torch.ones(_HEADS, **bf)
    grad = torch.randn(1, args.tokens, 4096, **bf)
    for rows, per_sm, warps in itertools.product((1, 2, 4), (2, 4, 8, 16), (2, 4, 8)):
        kernel._ROWS, kernel._PROGRAMS_PER_SM, kernel._WARPS = rows, per_sm, warps
        leaves = [t.clone().requires_grad_() for t in (scan, x, gate)]

        def forward():
            return kernel.gated_group_rms_norm(
                leaves[0],
                leaves[2],
                weight,
                1e-5,
                _GROUP,
                torch.bfloat16,
                skip_input=leaves[1],
                skip_scale=scale,
                head_dim=_HEAD_DIM,
            )

        out = forward()
        backward = lambda: torch.autograd.grad(out, leaves, grad, retain_graph=True)  # noqa: E731
        print(f"rows {rows} programs/SM {per_sm} warps {warps}: fwd {_ms(forward):.3f} ms, bwd {_ms(backward):.3f} ms")


if __name__ == "__main__":
    main()
