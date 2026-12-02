"""One Lightning Mamba mixer, forward and backward, per sweep point: the base's einsum scan, E2's scan with E8's
pointwise kernels, and E12's fused mixer. Prints a JSON line per arm and point, and with --profile the kernels by time.

    python scripts/benchmarks/e12_mixer_bench.py                      # the 12 sweep points, profiles at 1k, 4k, 16k
    python scripts/benchmarks/e12_mixer_bench.py --points 4096x1 --arms e2e8 e12 --profile 0

``saved_kib_per_token`` is what autograd holds for the backward of one unchecked mixer (parameters left out).
"""

import argparse
import contextlib
import gc
import json
import statistics
from collections import defaultdict

import torch
from transformers import NemotronHConfig
from transformers.models.nemotron_h import modeling_nemotron_h as nemotron_modeling

from tests.common.nemotron_h import nemotron_h_lightning_config
from tests.common.nemotron_scan_oracle import grouped_chunk_scan

STOCK_FORWARD = nemotron_modeling.NemotronHMamba2Mixer.forward


def _einsum_scan(hidden_states, dt, A, B, C, chunk_size, D, dt_bias, initial_states, dt_softplus, dt_limit, **_):
    with torch.autocast("cuda", enabled=False):
        return grouped_chunk_scan(hidden_states, dt, A, B, C, chunk_size, D, dt_bias, None, dt_softplus, dt_limit)[0]


@contextlib.contextmanager
def _stock_einsum():
    module = nemotron_modeling
    saved = module.mamba2_chunk_scan, module.mamba2_split_conv1d_scan_combined
    module.mamba2_chunk_scan, module.mamba2_split_conv1d_scan_combined = _einsum_scan, lambda *a, **k: None
    try:
        yield
    finally:
        module.mamba2_chunk_scan, module.mamba2_split_conv1d_scan_combined = saved


def einsum(mixer, hidden):
    with _stock_einsum():
        return STOCK_FORWARD(mixer, hidden)


def e2e8(mixer, hidden):
    from halo.kernels.mamba2_conv import causal_conv1d_silu
    from halo.kernels.mamba2_gated_norm import gated_group_rms_norm
    from halo.kernels.mamba2_scan import mamba2_scan

    m = mixer
    batch, length, _ = hidden.shape
    gate, conv_input, dt = m.in_proj(hidden).split([m.intermediate_size, m.conv_dim, m.num_heads], dim=-1)
    conv = causal_conv1d_silu(conv_input, m.conv1d.weight.squeeze(1), m.conv1d.bias)
    width = m.n_groups * m.ssm_state_size
    x, B, C = conv.split([m.intermediate_size, width, width], dim=-1)
    x = x.view(batch, length, m.num_heads, m.head_dim)
    grouped = (batch, length, m.n_groups, m.ssm_state_size)
    A = -torch.exp(m.A_log.float())
    with torch.autocast("cuda", enabled=False):
        y, _ = mamba2_scan(x, dt, A, B.view(grouped), C.view(grouped), m.D, m.dt_bias, True, m.time_step_limit)
    normed = gated_group_rms_norm(y, gate, m.norm.weight, m.norm.variance_epsilon, m.norm.group_size, hidden.dtype)
    return m.out_proj(normed)


def e12(mixer, hidden, keep=False):
    from halo.kernels.mamba2_mixer import MixerShape  # noqa: F401  (absent before E12, which skips the arm)
    from halo.models.families.nemotron_h import _mixer_forward_without_cache

    mixer.keep_scan_intermediates = keep
    return _mixer_forward_without_cache(mixer, hidden, None)


def e12_keep(mixer, hidden):
    return e12(mixer, hidden, keep=True)


ARMS = {"einsum": einsum, "e2e8": e2e8, "e12": e12, "e12_keep": e12_keep}
SWEEP = ["1024x1", "2048x1", "4096x1", "8192x1", "16384x1", "32768x1", "1024x48", "2048x24", "4096x12", "8192x6"]
SWEEP += ["16384x3"]


def build_mixer():
    torch.manual_seed(1234)
    config = NemotronHConfig(**nemotron_h_lightning_config())
    mixer = nemotron_modeling.NemotronHMamba2Mixer(config, layer_idx=0)
    mixer.time_step_limit = (0.0, float("inf"))
    mixer.keep_scan_intermediates = False
    return mixer.to(device="cuda", dtype=torch.bfloat16).train()


def kernel_table(run, top):
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        run()
        torch.cuda.synchronize()
    totals, counts = defaultdict(float), defaultdict(int)
    for event in prof.events():
        if event.device_type == torch.autograd.DeviceType.CUDA:
            totals[event.name[:70]] += event.device_time / 1e3
            counts[event.name[:70]] += 1
    ranked = sorted(totals.items(), key=lambda item: -item[1])
    return sum(counts.values()), sum(totals.values()), [(n, round(t, 3), counts[n]) for n, t in ranked[:top]]


def saved_bytes(run, params):
    """Bytes autograd holds for the backward of one forward, each storage once, parameters left out."""
    storages = {}
    skip = {p.untyped_storage().data_ptr() for p in params}

    def pack(tensor):
        storage = tensor.untyped_storage()
        if storage.data_ptr() not in skip:
            storages[storage.data_ptr()] = storage.nbytes()
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        out = run()
    del out
    return sum(storages.values())


def measure(arm, mixer, batch, length, reps, profile):
    hidden = (torch.randn(batch, length, mixer.hidden_size, device="cuda", dtype=torch.bfloat16)).requires_grad_()
    params = [p for p in mixer.parameters() if p.requires_grad]
    grad_out = torch.randn(batch, length, mixer.hidden_size, device="cuda", dtype=torch.bfloat16)

    def forward():
        return ARMS[arm](mixer, hidden)

    def step():
        torch.autograd.grad(forward(), [hidden, *params], grad_out)

    for _ in range(3):
        step()
    torch.cuda.synchronize()
    gc.collect()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    step()
    torch.cuda.synchronize()
    peak = (torch.cuda.max_memory_allocated() - base) / 2**20
    events = [[torch.cuda.Event(enable_timing=True) for _ in range(3)] for _ in range(reps)]
    for start, middle, end in events:
        start.record()
        out = forward()
        middle.record()
        torch.autograd.grad(out, [hidden, *params], grad_out)
        end.record()
        del out
    torch.cuda.synchronize()
    fwd = statistics.median(s.elapsed_time(m) for s, m, _ in events)
    total = statistics.median(s.elapsed_time(e) for s, _, e in events)
    row = {"arm": arm, "point": f"{length}x{batch}", "fwd_ms": round(fwd, 3), "fwd_bwd_ms": round(total, 3)}
    row["peak_mib"] = round(peak, 1)
    row["saved_kib_per_token"] = round(saved_bytes(forward, params) / (batch * length) / 1024, 2)
    if profile:
        launches, device_ms, top = kernel_table(step, profile)
        row.update(launches=launches, device_ms=round(device_ms, 3), kernels=top)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--points", nargs="+", default=SWEEP)
    parser.add_argument("--arms", nargs="+", default=list(ARMS))
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--profile", type=int, default=25, help="kernels to list per arm at the profiled points")
    parser.add_argument("--profile-points", nargs="+", default=["1024x1", "4096x1", "16384x1"])
    parser.add_argument("--memory-fraction", type=float, default=0.0)
    args = parser.parse_args()
    if args.memory_fraction:
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    mixer = build_mixer()
    print(json.dumps({"device": torch.cuda.get_device_name()}), flush=True)
    for point in args.points:
        length, batch = (int(v) for v in point.split("x"))
        for arm in args.arms:
            profile = args.profile if point in args.profile_points else 0
            try:
                row = measure(arm, mixer, batch, length, args.reps, profile)
            except torch.OutOfMemoryError:
                row = {"arm": arm, "point": point, "error": "out of memory"}
            except ImportError as error:
                row = {"arm": arm, "point": point, "error": f"not in this tree: {error}"}
            print(json.dumps(row), flush=True)
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
