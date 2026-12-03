"""The fused Mamba mixer and the scan at the release geometry: the epilogue's saved-score helper against the scan's
chunk table forward and backward, and the rebuilt score plane against the saved one, in both mixer modes."""

import torch

from halo.kernels.mamba2_mixer import MixerShape, mamba2_mixer
from halo.kernels.mamba2_scan import mamba2_scan, scan_layout
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

# Lightning's fp32 release backward fits only Hopper's 227 KB opt-in shared memory; Ampere's 164 KB launch fails.
_FP32_RELEASE_SMEM = 164 * 1024


def _release_mixer(device, dtype, keep):
    """Forward and backward through the fused mixer at the release geometry, one mode at a time."""
    shape = MixerShape(64, 64, 8, 128, 1e-5, 129)
    generator = torch.Generator(device=device).manual_seed(7)
    channels = shape.inner + 2 * shape.keys
    projection_width = shape.inner + channels + shape.heads

    def leaf(*dims):
        return (0.125 * torch.randn(dims, device=device, generator=generator, dtype=dtype)).requires_grad_()

    projected, weight, bias = leaf(1, shape.length, projection_width), leaf(channels, 4), leaf(channels)
    a, d, dt_bias = -torch.ones(shape.heads, device=device), leaf(shape.heads), leaf(shape.heads)
    norm_weight = torch.ones(shape.inner, device=device, dtype=dtype, requires_grad=True)
    layout = scan_layout(1, shape.length, None, None, device)
    output = mamba2_mixer(
        projected, weight, bias, dt_bias, a, d, norm_weight, shape, (0.0, 2.0), None, layout, keep=keep
    )
    grads = torch.autograd.grad(output.float().square().mean(), (projected, weight, bias, d, dt_bias, norm_weight))
    tensors = (output, *grads)
    assert all(torch.isfinite(t).all().item() for t in tensors)
    return tensors


def _release_scan(device, dtype, recompute):
    """Forward and backward through ``mamba2_scan`` at the release geometry, with and without the saved plane."""
    generator = torch.Generator(device=device).manual_seed(7)

    def leaf(*dims):
        return (0.125 * torch.randn(dims, device=device, generator=generator, dtype=dtype)).requires_grad_()

    x, dt = leaf(1, 129, 64, 64), leaf(1, 129, 64)
    b, c = leaf(1, 129, 8, 128), leaf(1, 129, 8, 128)
    a, d, bias = -torch.ones(64, device=device), leaf(64), leaf(64)
    out, final = mamba2_scan(
        x, dt, a, b, c, d, bias, True, (0.0, 2.0), return_final_states=True, recompute_scores=recompute
    )
    assert final is not None
    grads = torch.autograd.grad(out.square().mean() + final.square().mean(), (x, dt, b, c, d, bias))
    tensors = (out, final, *grads)
    assert all(torch.isfinite(t).all().item() for t in tensors)
    return tensors


def _check_mixer(device, dtype):
    both = {keep: _release_mixer(device, dtype, keep) for keep in (False, True)}
    names = ("output", "projected", "weight", "bias", "D", "dt_bias", "norm weight")
    for name, got in zip(names, zip(*both.values(), strict=True), strict=True):
        torch.testing.assert_close(got[1], got[0], rtol=0, atol=0, msg=f"keep and recompute disagree on {name}")


def _check_scan(device, dtype):
    saved, rebuilt = _release_scan(device, dtype, False), _release_scan(device, dtype, True)
    for got, want in zip(rebuilt, saved, strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


def _check_packed_capture(device, dtype):
    """A warmed packed table lets a packed mixer forward be captured and replayed; a cold one still raises."""
    shape = MixerShape(16, 32, 4, 64, 1e-5, 129)
    generator = torch.Generator(device=device).manual_seed(11)

    def leaf(*dims):
        return 0.125 * torch.randn(dims, device=device, generator=generator, dtype=dtype)

    channels = shape.inner + 2 * shape.keys
    projected = leaf(2, shape.length, shape.inner + channels + shape.heads)
    weight, bias = leaf(channels, 4), leaf(channels)
    a, d, dt_bias = -torch.ones(shape.heads, device=device), leaf(shape.heads), leaf(shape.heads)
    norm_weight = torch.ones(shape.inner, device=device, dtype=dtype)
    seq_idx = torch.zeros(2, shape.length, device=device, dtype=torch.int32)
    seq_idx[0, 60:] = 1
    seq_idx[1] = 2
    cu = torch.tensor([0, 60, 129, 258], device=device, dtype=torch.int32)
    cu_host = cu.cpu()  # a host to device or device to host copy inside a capture is not capturable

    def call(offsets, offsets_host):
        return mamba2_mixer(
            projected,
            weight,
            bias,
            dt_bias,
            a,
            d,
            norm_weight,
            shape,
            (0.0, 2.0),
            seq_idx,
            scan_layout(2, shape.length, offsets, offsets_host, device),
        )

    with torch.no_grad():
        warm = call(cu, cu_host)
        torch.testing.assert_close(warm, call(cu, cu_host), rtol=0, atol=0, msg="the cached table changed the output")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = call(cu, cu_host)
        graph.replay()
        torch.cuda.synchronize(device)
        torch.testing.assert_close(warm, captured, rtol=0, atol=0, msg="a replayed packed capture drifted")
    cold = torch.tensor([0, 129, 194, 258], device=device, dtype=torch.int32)
    cold_host = cold.cpu()
    with torch.no_grad():
        try:
            with torch.cuda.graph(torch.cuda.CUDAGraph()):
                call(cold, cold_host)
        except RuntimeError:
            pass
        else:
            raise AssertionError("a packed table first seen under capture must raise instead of copying from the host")


def _check_heads_split_groups():
    """The mixer path refuses a shape whose heads do not split into its groups, as the scan wrapper does."""
    shape = MixerShape(12, 32, 8, 64, 1e-5, 8)
    projected = torch.zeros(1, 8, shape.inner + 2 * shape.keys + shape.heads)
    try:
        mamba2_mixer(
            projected,
            torch.zeros(2 * shape.keys, 4),
            torch.zeros(2 * shape.keys),
            torch.zeros(shape.heads),
            -torch.ones(shape.heads),
            torch.zeros(shape.heads),
            torch.ones(shape.inner),
            shape,
            (0.0, 2.0),
            None,
            None,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("a shape whose heads do not split into its groups must be refused")


@gpu_test_main(exact_world_size=1, prefix="mamba2_release_edges")
def run(ctx):
    device = ctx.device
    fp32_fits = torch.cuda.get_device_properties(device).shared_memory_per_block_optin >= _FP32_RELEASE_SMEM
    checks: dict[str, bool] = {}
    for dtype in (torch.float32, torch.bfloat16):
        name = f"release mixer tail launch and keep parity {str(dtype).removeprefix('torch.')}"
        if dtype == torch.float32 and not fp32_fits:
            log(f"  {name}: skipped, the fp32 release backward needs more shared memory than this GPU has")
            continue
        record_check(checks, name, lambda dtype=dtype: _check_mixer(device, dtype))
        name = f"release scan saved and rebuilt scores equal {str(dtype).removeprefix('torch.')}"
        if dtype == torch.float32 and not fp32_fits:
            log(f"  {name}: skipped, the fp32 release backward needs more shared memory than this GPU has")
            continue
        record_check(checks, name, lambda dtype=dtype: _check_scan(device, dtype))
    record_check(
        checks, "packed mixer capture after a warm table", lambda: _check_packed_capture(device, torch.bfloat16)
    )
    record_check(checks, "heads that do not split into groups refused", _check_heads_split_groups)
    return {"checks": checks}


if __name__ == "__main__":
    run()
