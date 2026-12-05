#!/usr/bin/env python
"""Where one Inkling-2-Mini attention layer's time goes: three diagnostics of one HF job, forward and backward of the
model's own call (``inkling2_relative_flex_attention``) on CUDA events, 24 query heads over 8 KV heads of 128, a
relative bias plane 1,024 wide, one sink per query, bf16, batch 1.

    python scripts/profiling/inkling2_diag_layer.py --part sweep   --out DIR   # (a) FlexAttention kernel_options
    python scripts/profiling/inkling2_diag_layer.py --part atomics --out DIR   # (b) the bias gradient's share
    python scripts/profiling/inkling2_diag_layer.py --part plane   --out DIR   # (c) the bias plane pipeline
    python scripts/profiling/inkling2_diag_layer.py --part short   --out DIR   # (d) the forward tile on short and packed rows

``sweep`` takes ``--window N`` for a sliding layer (the default is the full layer), ``--arm-set forward`` for the short
list of the forward tile (base, ``BLOCKS_ARE_CONTIGUOUS``, the forward tiles, one combined arm, the base again) and
``--check-documents A,B,C`` for the lengths of the packed row each arm's values are checked on (default two equal
documents, which sit on 128 token tile edges; unequal ones do not).

``short`` compares the forward tile ``BLOCK_M`` 64, ``BLOCK_N`` 128, alone and with ``BLOCKS_ARE_CONTIGUOUS``, to the
stock tile on rows of 129 to 1,500 tokens, batch 1 and 2, one document and packed unequal documents, full and sliding.
It reports each case's largest difference over the stock tile's largest value, or the error the case raised.

``sweep`` times the FULL layer (every key, the bias read out to the extent) at 4,096, 8,192 and 16,384 tokens under
single changes of ``kernel_options`` on top of the tiles the model runs today (``_MEASURED_KERNEL_OPTIONS``, the
fed01cf2 entry): ``WRITE_DQ``, ``USE_TMA``, ``BLOCKS_ARE_CONTIGUOUS``, ``ROWS_GUARANTEED_SAFE``, the forward tile
(``BLOCK_M``, ``BLOCK_N``), then the forward and backward stages and warps and a backward tile, then one arm that
combines every change that won. Each arm reports forward alone and forward plus backward, the arm's output and the
four gradients against the baseline's at 4,096 tokens over two packed documents, and a baseline measured again at the
end so the noise band is in the same file.

``atomics`` times the same layer with the bias gradient path on, with the captured bias detached (no gradient for it:
wrong math, timing only, so how much of the backward is the bias gradient's same-address atomics shows), and with the
plane padded by 64 columns that absorb every far score's gradient (the ``extent + kv % 64`` index of
``reports/2026-12-05-fanout-1-architecture.md`` idea 4, exact because the pad columns are zero).

``plane`` times the bias module around the flex call: the plane's forward (``relative_states @ proj``, 16 wide factors
to 1,024 wide), the backward as the model runs it (cast of the fp32 gradient to bf16, one GEMM for the factors' gradient,
and the projection's gradient too where it trains), against one Triton kernel that reads the fp32 gradient once.

The module's own functions are patched for the timing only (``resolve_kernel_options``, ``_relative_score_mod``); the
call, the block mask, the sink rescale and the autograd graph are the model's. ``position_ids`` are passed so the block
mask is built once per length, as it is across a model's layers."""

# ruff: noqa: B023, F821, PLC0415
from __future__ import annotations

import argparse
import contextlib
import os
import time

import _diag_common as common
import torch
import triton
import triton.language as tl

from halo.models.attention import inkling2_relative_flex as fx

HEADS, KV_HEADS, WIDTH, EXTENT, D_REL = 24, 8, 128, 1024, 16
SCALE = WIDTH**-0.5
PAD = 64  # columns the padded plane adds, one per residue of the key index
LENGTHS = (4096, 8192, 16384)
MAX_ERROR = 0.01  # largest difference over the base's largest value an arm may show and still join the combined arm
FORWARD_TILE = {"BLOCK_M": 64, "BLOCK_N": 128}

_RESOLVE = fx.resolve_kernel_options
_SCORE_MOD = fx._relative_score_mod


# --- the layer ----------------------------------------------------------------------------------------------------


def make_inputs(batch: int, length: int, device: torch.device, plane_columns: int = EXTENT) -> dict[str, torch.Tensor]:
    """One layer's tensors in the layouts the model hands over; the relative plane is ``[batch, length, heads, columns]``
    (the patch emits it transposed, the call takes ``.transpose(1, 2)``), its columns past ``EXTENT`` zero."""
    generator = torch.Generator(device=device).manual_seed(length + batch)

    def randn(*shape):
        return torch.randn(*shape, device=device, dtype=torch.bfloat16, generator=generator)

    relative = randn(batch, length, HEADS, EXTENT)
    if plane_columns > EXTENT:
        relative = torch.cat([relative, relative.new_zeros(batch, length, HEADS, plane_columns - EXTENT)], dim=-1)
    return {
        "query": randn(batch, HEADS, length, WIDTH),
        "key": randn(batch, KV_HEADS, length, WIDTH),
        "value": randn(batch, KV_HEADS, length, WIDTH),
        "relative": relative,
        "sinks": randn(batch, HEADS, length, 1),
        "grad_out": randn(batch, length, HEADS, WIDTH),
    }


def document_positions(lengths: tuple[int, ...], device: torch.device) -> torch.Tensor:
    """``position_ids`` of one row holding documents of exactly these lengths."""
    return torch.cat([torch.arange(n, device=device) for n in lengths])[None]


def packed_positions(length: int, documents: int, device: torch.device) -> torch.Tensor:
    """``position_ids`` of one row holding ``documents`` documents of equal length (one: the plain causal row)."""
    span = length // documents
    return torch.cat(
        [torch.arange(span, device=device) for _ in range(documents)]
        + [torch.arange(length - span * documents, device=device)]
    )[None]  # noqa: E501


class Layer:
    """One layer's forward and backward over fixed leaves, so the timed region is the call's own work."""

    def __init__(self, inputs: dict[str, torch.Tensor], window: int | None, position_ids: torch.Tensor) -> None:
        self.leaves = {n: t.detach().clone().requires_grad_() for n, t in inputs.items() if n != "grad_out"}
        self.grad_out = inputs["grad_out"]
        self.window = window
        self.position_ids = position_ids

    def forward(self) -> torch.Tensor:
        leaves = self.leaves
        out, _ = fx.inkling2_relative_flex_attention(
            None,
            leaves["query"],
            leaves["key"],
            leaves["value"],
            None,
            SCALE,
            sliding_window=self.window,
            position_bias=leaves["relative"].transpose(1, 2),
            sinks=leaves["sinks"],
            position_ids=self.position_ids,
        )
        return out

    def fwd(self) -> None:
        self.forward()

    def fwd_bwd(self) -> None:
        for leaf in self.leaves.values():
            leaf.grad = None
        self.forward().backward(self.grad_out)

    def values(self) -> dict[str, torch.Tensor]:
        """The output and the gradient of every leaf, as fp32 copies."""
        for leaf in self.leaves.values():
            leaf.grad = None
        out = self.forward()
        out.backward(self.grad_out)
        found = {"out": out.detach().float().clone()}
        for name, leaf in self.leaves.items():
            found[f"d_{name}"] = leaf.grad.float().clone() if leaf.grad is not None else torch.zeros(())
        return found


def padded_score_mod(position_bias: torch.Tensor):
    """The model's score_mod over a plane ``PAD`` columns wider: a score past the extent adds the zero in the pad column
    ``extent + kv % PAD`` instead of the clamped last column, so its gradient lands on ``PAD`` addresses, not one."""
    extent = position_bias.shape[-1] - PAD

    def score_mod(score, b, h, q_idx, kv_idx):
        distance = q_idx - kv_idx
        index = torch.where(distance < extent, torch.clamp(distance, 0, extent - 1), extent + kv_idx % PAD)
        return score + position_bias[b, h, q_idx, index]

    return score_mod


@contextlib.contextmanager
def patched(options: dict | str | None, bias: str = "grad"):
    """Run the model's call with ``options`` as its kernel options ("current": the model's own choice, None: no options)
    and the bias in one of three modes: "grad" (the model's), "detached" (a captured bias with no gradient), "padded"."""
    captured = dict(options) if isinstance(options, dict) else options
    if options != "current":
        fx.resolve_kernel_options = lambda query, key, extent, scaling, windowed=False: captured
    if bias == "detached":
        fx._relative_score_mod = lambda position_bias: _SCORE_MOD(position_bias.detach())
    elif bias == "padded":
        fx._relative_score_mod = padded_score_mod
    try:
        yield
    finally:
        fx.resolve_kernel_options = _RESOLVE
        fx._relative_score_mod = _SCORE_MOD


def current_options(device: torch.device, windowed: bool = False) -> dict | None:
    """The tiles the model runs for this signature on this device (the fed01cf2 entry on an H200), for a windowed call
    or a full layer's."""
    query = torch.empty(1, HEADS, 8, WIDTH, device=device, dtype=torch.bfloat16)
    key = torch.empty(1, KV_HEADS, 8, WIDTH, device=device, dtype=torch.bfloat16)
    found = _RESOLVE(query, key, EXTENT, SCALE, windowed)
    return None if found is None else dict(found)


def attention_flops(length: int, window: int | None, backward: bool) -> float:
    """Matmul FLOPs of the layer over one causal document: 4 H D per score pair forward, 14 H D with the backward
    (five matmuls recompute included, 2.5 times the forward's two)."""
    if window is None or window >= length:
        pairs = length * (length + 1) / 2
    else:  # the first `window` queries reach every earlier key, each later one exactly `window` keys
        pairs = window * (window + 1) / 2 + (length - window) * window
    return (14 if backward else 4) * HEADS * WIDTH * pairs


def times_of(layer: Layer, repeats: int) -> dict:
    """Forward alone and forward plus backward of one layer, milliseconds, and the peak GiB the pair held above its start."""
    on_gpu = torch.cuda.is_available()
    if on_gpu:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated() if on_gpu else 0
    both = common.time_cuda(layer.fwd_bwd, repeats)
    peak = (torch.cuda.max_memory_allocated() - base) / 2**30 if on_gpu else 0.0
    forward = common.time_cuda(layer.fwd, repeats)
    return {"fwd_bwd": both, "fwd": forward, "bwd_ms": both["median"] - forward["median"], "peak_gib": peak}


def relative_error(found: dict[str, torch.Tensor], reference: dict[str, torch.Tensor]) -> dict[str, float]:
    """Largest absolute difference of each value against the reference's, as a share of the reference's largest."""
    errors = {}
    for name, value in found.items():
        ref = reference[name]
        if value.shape != ref.shape:  # the padded plane's gradient: compare its first EXTENT columns
            value = value[..., : ref.shape[-1]]
        scale = float(ref.abs().max()) or 1.0
        errors[name] = float((value - ref).abs().max()) / scale
    return errors


def fused_kernel_names(call) -> list[str]:
    """The FlexAttention kernels the call launches, so a sweep that fell back to the eager path cannot read as a result."""
    from torch.profiler import ProfilerActivity, profile

    call()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        call()
        torch.cuda.synchronize()
    return sorted({event.key for event in prof.key_averages() if "flex_attention" in event.key})


# --- (a) the kernel_options sweep -----------------------------------------------------------------------------------


class Arm:
    def __init__(self, name: str, options: dict | None, note: str = "") -> None:
        self.name, self.options, self.note = name, options, note

    def __repr__(self) -> str:
        return f"Arm({self.name!r}, {self.options})"


def flag_arms(current: dict | None) -> list[Arm]:
    """The single-flag arms on top of the current tiles."""
    base = dict(current or {})
    return [
        Arm("WRITE_DQ=False", {**base, "WRITE_DQ": False}, "bias gradient scattered in the dK loop"),
        Arm("USE_TMA=True", {**base, "USE_TMA": True}, "falls back to False where the operands' strides forbid it"),
        Arm("BLOCKS_ARE_CONTIGUOUS=True", {**base, "BLOCKS_ARE_CONTIGUOUS": True}, "needs the output check"),
        Arm("ROWS_GUARANTEED_SAFE=True", {**base, "ROWS_GUARANTEED_SAFE": True}, "unsafe on a row with no key"),
    ]


def forward_tile_arms(current: dict | None) -> list[Arm]:
    base = dict(current or {})
    return [
        Arm(f"fwd BLOCK_M={m} BLOCK_N={n}", {**base, "BLOCK_M": m, "BLOCK_N": n})
        for m in (64, 128)
        for n in (32, 64, 128)
    ]


def forward_set_arms(current: dict | None) -> list[Arm]:
    """The short list for a layer whose forward tile is the question: the contiguous flag and the forward tiles that
    fit (128 by 128 is refused for shared memory)."""
    flags = [arm for arm in flag_arms(current) if arm.name.startswith("BLOCKS_ARE_CONTIGUOUS")]
    tiles = [arm for arm in forward_tile_arms(current) if arm.name != "fwd BLOCK_M=128 BLOCK_N=128"]
    return flags + tiles


def forward_pipeline_arms(current: dict | None, block_m: int, block_n: int) -> list[Arm]:
    base = {**(current or {}), "BLOCK_M": block_m, "BLOCK_N": block_n}
    return [
        Arm(f"fwd {block_m}x{block_n} stages={s} warps={w}", {**base, "fwd_num_stages": s, "fwd_num_warps": w})
        for s, w in ((2, 8), (4, 8), (3, 4), (4, 4))
    ]


def backward_arms(current: dict | None) -> list[Arm]:
    base = dict(current or {})
    return [
        Arm("bwd stages=2", {**base, "bwd_num_stages": 2}),
        Arm("bwd stages=4", {**base, "bwd_num_stages": 4}),
        Arm("bwd warps=4", {**base, "bwd_num_warps": 4}),
        Arm("bwd tiles 64/128/128/64", {**base, "BLOCK_M1": 64, "BLOCK_N1": 128, "BLOCK_M2": 128, "BLOCK_N2": 64}),
        Arm("pinned tiles 32/64/64/32 (before fed01cf2)", dict(fx._PINNED_KERNEL_OPTIONS)),
    ]


def combined_arm(current: dict | None, results: list[dict], gain: float) -> Arm | None:
    """One arm holding the option changes of every arm at least ``gain`` faster than the baseline, the fastest arm
    winning a key two arms set differently. None when no arm qualifies, or the arms' changes cannot be applied
    together."""
    base = dict(current or {})
    winners = sorted(
        (
            r
            for r in results
            if r.get("geo_vs_base")
            and r["geo_vs_base"] <= 1 - gain
            and max(r.get("error_vs_base", {}).values(), default=0.0) <= MAX_ERROR  # a wrong result is no winner
        ),
        key=lambda r: -r["geo_vs_base"],
    )  # noqa: E501
    merged = dict(base)
    for row in winners:  # slowest first, so the fastest arm's value is written last
        if row["arm"].startswith("pinned"):
            continue
        if isinstance(row["options"], dict):
            merged.update({k: v for k, v in row["options"].items() if base.get(k) != v})
    return None if merged == base else Arm("combined", merged, f"changes of the arms {[w['arm'] for w in winners]}")


def run_arm(
    arm: Arm, layers: dict[int, Layer], repeats: int, reference: dict | None, check_layer: Layer | None
) -> dict:
    """Compile and time one arm at every length; the arm's values against the reference where one is given."""
    row: dict = {"arm": arm.name, "options": arm.options, "note": arm.note, "lengths": {}}
    with patched(arm.options):
        began = time.perf_counter()
        first = next(iter(layers.values()))
        first.fwd_bwd()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        row["compile_s"] = time.perf_counter() - began
        for length, layer in layers.items():
            measured = times_of(layer, repeats)
            measured["tflops_fwd_bwd"] = attention_flops(length, layer.window, True) / (
                max(measured["fwd_bwd"]["median"], 1e-9) * 1e9
            )
            row["lengths"][length] = measured
        if check_layer is not None and reference is not None:
            row["error_vs_base"] = relative_error(check_layer.values(), reference)
    return row


def rank_against(row: dict, base: dict) -> None:
    """Ratios of this arm's forward plus backward and forward alone to the baseline's, per length and as a geomean."""
    ratios, forwards = [], []
    for length, measured in row["lengths"].items():
        both = measured["fwd_bwd"]["median"] / max(base["lengths"][length]["fwd_bwd"]["median"], 1e-9)
        fwd = measured["fwd"]["median"] / max(base["lengths"][length]["fwd"]["median"], 1e-9)
        measured["ratio_fwd_bwd"], measured["ratio_fwd"] = both, fwd
        ratios.append(both)
        forwards.append(fwd)
    row["geo_vs_base"] = common.geomean([max(r, 1e-9) for r in ratios])
    row["geo_fwd_vs_base"] = common.geomean([max(r, 1e-9) for r in forwards])


def part_sweep(args, device: torch.device) -> common.Report:
    clock = common.Clock(args.budget_s)
    current = current_options(device, args.window is not None)
    report = common.Report(
        args.out,
        "layer-sweep",
        {
            "part": "sweep",
            "window": args.window,
            "arm_set": args.arm_set,
            "check_documents": args.check_documents,
            "current": current,
            "lengths": args.lengths,
            "repeats": args.repeats,
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        },
    )  # noqa: E501
    layers = {
        length: Layer(make_inputs(1, length, device), args.window, packed_positions(length, 1, device))
        for length in args.lengths
    }
    if args.check_documents and sum(args.check_documents) == args.check_length:
        check_positions = document_positions(args.check_documents, device)
    else:
        check_positions = packed_positions(args.check_length, 2, device)
    check = Layer(make_inputs(1, args.check_length, device), args.window, check_positions)
    with patched("current"):
        if device.type == "cuda":
            names = fused_kernel_names(next(iter(layers.values())).fwd_bwd)
            report.set("flex_kernels", names)
            if not any("tem_fused_flex_attention" in name for name in names):
                raise SystemExit(f"FLEX_SWEEP_INVALID: no FlexAttention Triton kernel launched, only {names}")
        reference = check.values()
        noise = check.values()
    report.set("baseline_self_error", relative_error(noise, reference))
    arms = [Arm("base", "current", "the model's own tiles")]
    results: list[dict] = []
    if args.arm_set == "forward":
        queue = list(arms) + forward_set_arms(current)
    else:
        queue = list(arms) + flag_arms(current) + forward_tile_arms(current) + backward_arms(current)
    forward_stage_done = args.arm_set == "forward"
    base_row: dict | None = None
    index = 0
    while index < len(queue) and not (args.max_arms and len(results) >= args.max_arms):
        arm = queue[index]
        index += 1
        if not clock.has(60 if base_row else 240):
            report.error(arm.name, RuntimeError(f"skipped, {clock.left():.0f} s of the part's budget left"))
            continue
        try:
            row = run_arm(arm, layers, args.repeats, reference, check)
        except Exception as error:  # noqa: BLE001, a tiling this device refuses is one arm's answer
            report.error(arm.name, error)
            continue
        if base_row is None:
            base_row = row
        rank_against(row, base_row)
        results.append(row)
        report.row("ARM", row)
        if not forward_stage_done and index >= 1 + len(flag_arms(current)) + len(forward_tile_arms(current)):
            forward_stage_done = True
            tiles = [r for r in results if r["arm"].startswith("fwd BLOCK_M=")]
            best = min(tiles, key=lambda r: r["geo_fwd_vs_base"], default=None)
            if best is not None:
                queue[index:index] = forward_pipeline_arms(
                    current, best["options"]["BLOCK_M"], best["options"]["BLOCK_N"]
                )
    joined = None if args.max_arms else combined_arm(current, results, args.combine_gain)
    if joined is not None and clock.has(60):
        try:
            row = run_arm(joined, layers, args.repeats, reference, check)
            rank_against(row, base_row)
            results.append(row)
            report.row("ARM", row)
        except Exception as error:  # noqa: BLE001
            report.error("combined", error)
    if clock.has(30) and base_row is not None and not args.max_arms:  # the baseline again: the noise band of this run
        try:
            again = run_arm(Arm("base again", "current", "noise band"), layers, args.repeats, None, None)
            rank_against(again, base_row)
            report.row("ARM", again)
        except Exception as error:  # noqa: BLE001
            report.error("base again", error)
    report.set("seconds", clock.spent())
    report.finish("DIAG_SWEEP")
    return report


# --- (d) the forward tile on short and packed rows ----------------------------------------------------------------------

# (length, batch, document lengths per row): a hidden short input, a batch of two, documents off the 128 token tile edges.
SHORT_CASES = (
    (129, 1, (129,)),
    (200, 2, (200,)),
    (300, 1, (100, 200)),
    (1100, 2, (1100,)),
    (1500, 1, (700, 800)),
)


def part_short(args, device: torch.device) -> common.Report:
    """The forward tile against the stock tile on short rows, batch 2 and packed unequal documents, for a full layer
    and a sliding one: each case's values over the stock tile's, or the error the case raised."""
    clock = common.Clock(args.budget_s)
    report = common.Report(
        args.out, "layer-short", {"part": "short", "window": EXTENT, "device": str(device), "cases": SHORT_CASES}
    )
    for window in (None, EXTENT):
        stock = current_options(device, window is not None)
        arms = {
            "stock": stock,
            "fwd 64x128": {**(stock or {}), **FORWARD_TILE},
            "fwd 64x128 + contiguous": {**(stock or {}), **FORWARD_TILE, "BLOCKS_ARE_CONTIGUOUS": True},
        }
        for length, batch, documents in SHORT_CASES:
            if not clock.has(20):
                report.error(f"{length}x{batch}", RuntimeError("skipped, the part's budget is spent"))
                continue
            inputs = make_inputs(batch, length, device)
            positions = document_positions(documents, device)
            row = {
                "layer": "full" if window is None else "sliding",
                "length": length,
                "batch": batch,
                "documents": documents,
            }
            reference = None
            for name, options in arms.items():
                try:
                    with patched(options):
                        values = Layer(inputs, window, positions).values()
                    reference = values if reference is None else reference
                    errors = relative_error(values, reference)
                    row[name] = {"max": max(errors.values()), "by_value": errors}
                except Exception as error:  # noqa: BLE001, one case's answer, not the part's
                    row[name] = {"error": f"{type(error).__name__}: {error}"[:300]}
            report.row("SHORT", row)
    report.set("seconds", clock.spent())
    report.finish("DIAG_SHORT")
    return report


# --- (b) the bias gradient's atomics ---------------------------------------------------------------------------------


def part_atomics(args, device: torch.device) -> common.Report:
    clock = common.Clock(args.budget_s)
    current = current_options(device)
    report = common.Report(
        args.out,
        "layer-atomics",
        {
            "part": "atomics",
            "current": current,
            "lengths": args.lengths,
            "repeats": args.repeats,
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        },
    )  # noqa: E501
    # Each mode on the full layer (window None) and, for the first two, on a sliding layer (window = the extent).
    modes = [
        ("grad", None, EXTENT),
        ("detached", None, EXTENT),
        ("padded", None, EXTENT + PAD),
        ("grad", EXTENT, EXTENT),
        ("detached", EXTENT, EXTENT),
    ]  # noqa: E501
    for length in args.lengths:
        position_ids = packed_positions(length, 1, device)
        by_columns: dict[int, dict] = {}
        for bias, window, columns in modes:
            label = f"{bias}/{'full' if window is None else 'sliding'}"
            if not clock.has(45):
                report.error(f"{label}@{length}", RuntimeError("skipped, the part's budget is spent"))
                continue
            try:
                if columns not in by_columns:
                    by_columns[columns] = make_inputs(1, length, device, columns)
                layer = Layer(by_columns[columns], window, position_ids)
                with patched(current, bias):
                    began = time.perf_counter()
                    layer.fwd_bwd()
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    compile_s = time.perf_counter() - began
                    row = {
                        "mode": bias,
                        "layer": "full" if window is None else "sliding",
                        "length": length,
                        "compile_s": compile_s,
                        **times_of(layer, args.repeats),
                    }  # noqa: E501
                    row["tflops_fwd_bwd"] = attention_flops(length, window, True) / (
                        max(row["fwd_bwd"]["median"], 1e-9) * 1e9
                    )
                    if (
                        length == args.check_length and bias == "padded"
                    ):  # the padded plane's output and gradients against the plain plane's
                        plain = Layer(make_inputs(1, length, device), window, position_ids)
                        with patched(current, "grad"):
                            reference = plain.values()
                        row["error_vs_grad"] = relative_error(layer.values(), reference)
                    if device.type == "cuda" and bias == "detached" and length == args.lengths[0]:
                        row["flex_kernels"] = fused_kernel_names(layer.fwd_bwd)
                report.row("ATOMICS", row)
                del layer
            except Exception as error:  # noqa: BLE001
                report.error(f"{label}@{length}", error)
        by_columns.clear()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    report.set("seconds", clock.spent())
    report.finish("DIAG_ATOMICS")
    return report


# --- (c) the bias plane pipeline ---------------------------------------------------------------------------------------


@triton.jit
def _bias_grad_kernel(
    grad_ptr,
    rs_ptr,
    proj_ptr,
    drs_ptr,
    part_ptr,
    rows,
    E: tl.constexpr,
    D: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_E: tl.constexpr,
    DPROJ: tl.constexpr,
):
    """One program per ``BLOCK_R`` rows of the plane's fp32 gradient ``[rows, E]``: the factors' gradient
    ``drs = bf16(grad) @ proj.T`` ``[rows, D]`` and, where ``DPROJ``, this block's share of the projection's gradient
    ``rs.T @ bf16(grad)`` ``[D, E]`` into ``part_ptr[pid]``. The gradient is read once, as fp32, rounded to bf16 in
    registers as the model's cast does."""
    pid = tl.program_id(0)
    r = (pid * BLOCK_R + tl.arange(0, BLOCK_R)).to(tl.int64)
    d = tl.arange(0, D)
    row_ok = r < rows
    acc = tl.zeros([BLOCK_R, D], dtype=tl.float32)
    if DPROJ:
        rs = tl.load(rs_ptr + r[:, None] * D + d[None, :], mask=row_ok[:, None], other=0.0)
    for e0 in range(0, E, BLOCK_E):
        e = e0 + tl.arange(0, BLOCK_E)
        g = tl.load(grad_ptr + r[:, None] * E + e[None, :], mask=row_ok[:, None], other=0.0).to(tl.bfloat16)
        p = tl.load(proj_ptr + d[None, :] * E + e[:, None])
        acc += tl.dot(g, p)
        if DPROJ:
            part = tl.dot(tl.trans(rs), g)
            tl.store(part_ptr + pid.to(tl.int64) * D * E + d[:, None] * E + e[None, :], part)
    tl.store(drs_ptr + r[:, None] * D + d[None, :], acc, mask=row_ok[:, None])


def fused_bias_grad(
    grad32: torch.Tensor, rs: torch.Tensor, proj: torch.Tensor, dproj: bool, block_r: int = 128, block_e: int = 64
):
    """``(drs [rows, D] fp32, dproj [D, E] fp32 or None)`` from the plane's fp32 gradient, in one read of it."""
    rows, columns = grad32.numel() // grad32.shape[-1], grad32.shape[-1]
    programs = triton.cdiv(rows, block_r)
    drs = torch.empty(rows, D_REL, device=grad32.device, dtype=torch.float32)
    partial = torch.empty(programs, D_REL, columns, device=grad32.device, dtype=torch.float32) if dproj else drs
    _bias_grad_kernel[(programs,)](
        grad32,
        rs,
        proj,
        drs,
        partial,
        rows,
        E=columns,
        D=D_REL,
        BLOCK_R=block_r,
        BLOCK_E=block_e,
        DPROJ=dproj,
        num_warps=4,
    )
    return drs, (partial.sum(0) if dproj else None)


def part_plane(args, device: torch.device) -> common.Report:
    clock = common.Clock(args.budget_s)
    report = common.Report(
        args.out,
        "layer-plane",
        {
            "part": "plane",
            "lengths": args.lengths,
            "repeats": args.repeats,
            "d_rel": D_REL,
            "extent": EXTENT,
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        },
    )  # noqa: E501
    generator = torch.Generator(device=device).manual_seed(7)
    for length in args.lengths:
        if not clock.has(20):
            report.error(f"plane@{length}", RuntimeError("skipped, the part's budget is spent"))
            continue
        try:
            rows = length * HEADS
            rs = torch.randn(1, length, HEADS, D_REL, device=device, dtype=torch.bfloat16, generator=generator)
            proj = torch.randn(D_REL, EXTENT, device=device, dtype=torch.bfloat16, generator=generator)
            grad32 = torch.randn(1, length, HEADS, EXTENT, device=device, dtype=torch.float32, generator=generator)
            rs_leaf = rs.clone().requires_grad_()
            proj_leaf = proj.clone().requires_grad_()
            plane_bytes = rows * EXTENT * 2
            row: dict = {"length": length, "plane_mib": plane_bytes / 2**20, "grad_fp32_mib": plane_bytes * 2 / 2**20}

            def timed(name, call):
                row[name] = common.time_cuda(call, args.repeats * 2, warmup=3)

            timed(
                "plane_forward_no_grad", lambda: rs @ proj
            )  # the plane's build, which a rebuild in the backward repeats
            timed("plane_forward_with_grad", lambda: rs_leaf @ proj)  # the model's forward: rs trains, proj is frozen
            timed("cast_fp32_to_bf16", lambda: grad32.to(torch.bfloat16))
            grad16 = grad32.to(torch.bfloat16)
            flat16 = grad16.view(-1, EXTENT)
            timed("gemm_drs", lambda: flat16 @ proj.t())
            timed("gemm_dproj", lambda: rs.view(-1, D_REL).t() @ flat16)

            def as_is(train_proj: bool):
                def call():
                    g16 = grad32.to(torch.bfloat16).view(-1, EXTENT)
                    drs = g16 @ proj.t()
                    if train_proj:
                        return drs, rs.view(-1, D_REL).t() @ g16
                    return drs, None

                return call

            timed("asis_backward_frozen_proj", as_is(False))  # the model's row: cast plus one GEMM
            timed("asis_backward_trainable_proj", as_is(True))  # the idea's description: cast plus two GEMMs
            timed("fused_backward_frozen_proj", lambda: fused_bias_grad(grad32, rs, proj, False))
            timed("fused_backward_trainable_proj", lambda: fused_bias_grad(grad32, rs, proj, True))
            # What the kernels compute, against fp64 over the bf16 rounded gradient the model's cast produces.
            reference_drs = flat16.double() @ proj.double().t()
            reference_dproj = rs.view(-1, D_REL).double().t() @ flat16.double()
            asis_drs, asis_dproj = as_is(True)()
            fused_drs, fused_dproj = fused_bias_grad(grad32, rs, proj, True)
            scale_drs, scale_dproj = float(reference_drs.abs().max()), float(reference_dproj.abs().max())
            row["error_vs_fp64"] = {
                "asis_drs": float((asis_drs.double() - reference_drs).abs().max()) / scale_drs,
                "asis_dproj": float((asis_dproj.double() - reference_dproj).abs().max()) / scale_dproj,
                "fused_drs": float((fused_drs.double() - reference_drs).abs().max()) / scale_drs,
                "fused_dproj": float((fused_dproj.double() - reference_dproj).abs().max()) / scale_dproj,
            }
            medians = {k: v["median"] for k, v in row.items() if isinstance(v, dict) and "median" in v}
            row["bytes_gb"] = {"grad_fp32_read": plane_bytes * 2 / 1e9, "asis_traffic": plane_bytes * 4 / 1e9}
            row["achieved_gb_s"] = {
                "fused_frozen": plane_bytes * 2 / 1e9 / (max(medians["fused_backward_frozen_proj"], 1e-9) * 1e-3),
                "asis_frozen": plane_bytes * 4 / 1e9 / (max(medians["asis_backward_frozen_proj"], 1e-9) * 1e-3),
            }
            row["ratio_fused_over_asis"] = {
                "frozen_proj": medians["fused_backward_frozen_proj"] / max(medians["asis_backward_frozen_proj"], 1e-9),
                "trainable_proj": medians["fused_backward_trainable_proj"]
                / max(medians["asis_backward_trainable_proj"], 1e-9),
            }
            report.row("PLANE", row)
            del grad32, grad16, flat16, rs_leaf, proj_leaf
            if device.type == "cuda":
                torch.cuda.empty_cache()
        except Exception as error:  # noqa: BLE001
            report.error(f"plane@{length}", error)
    report.set("seconds", clock.spent())
    report.finish("DIAG_PLANE")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--part", choices=("sweep", "atomics", "plane", "short"), required=True)
    parser.add_argument(
        "--window", type=int, help="sweep: time a sliding layer of this window (default the full layer)"
    )
    parser.add_argument(
        "--arm-set",
        choices=("all", "forward"),
        default="all",
        help="sweep: every arm, or the short list of the forward tile",
    )
    parser.add_argument(
        "--check-documents",
        type=lambda text: tuple(int(n) for n in text.split(",")),
        help="sweep: comma separated document lengths of the checked row, summing to --check-length",
    )
    parser.add_argument("--out", help="directory the part's JSON goes to")
    parser.add_argument("--length", type=int, action="append", help="a length to time (default 4096, 8192, 16384)")
    parser.add_argument("--repeats", type=int, default=5, help="timed calls per reading")
    parser.add_argument(
        "--budget-s", type=float, default=600.0, help="wall seconds the part may spend before it skips what is left"
    )  # noqa: E501
    parser.add_argument(
        "--check-length",
        type=int,
        default=4096,
        help="the length of the two-document row each arm's values are checked at",
    )  # noqa: E501
    parser.add_argument("--no-smoke", action="store_true", help="skip the tiny-shape run of the part that comes first")
    parser.add_argument(
        "--combine-gain", type=float, default=0.01, help="the share an arm must win to join the combined arm"
    )  # noqa: E501
    parser.add_argument(
        "--device", default="cuda", help="cuda, or cpu to run the harness once over tiny shapes (no timing)"
    )  # noqa: E501
    args = parser.parse_args()
    args.lengths = tuple(args.length) if args.length else LENGTHS
    args.max_arms = None
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        print("This bench times CUDA kernels: run it on a GPU machine.")
        return 1
    try:  # one compiled graph per option set: the default cache holds eight
        import torch._dynamo.config as dynamo_config

        dynamo_config.cache_size_limit = 512
        dynamo_config.accumulated_cache_size_limit = 2048
    except Exception:  # noqa: BLE001, an older torch names it differently
        pass
    if device.type == "cuda":
        print(
            f"{torch.cuda.get_device_name(device)}, torch {torch.__version__}, {HEADS}/{KV_HEADS} heads of {WIDTH}, extent {EXTENT}",
            flush=True,
        )  # noqa: E501
    # Every arm names its tiles itself, on top of the stock forward tile.
    os.environ[fx.FORWARD_TILES_ENV] = "off"
    part = {"sweep": part_sweep, "atomics": part_atomics, "plane": part_plane, "short": part_short}[args.part]
    if (
        not args.no_smoke
    ):  # the part at 256 tokens first, so a bug of the harness fails in seconds, not after the compiles
        small = argparse.Namespace(
            **{
                **vars(args),
                "lengths": (256,),
                "out": None,
                "budget_s": 300.0,
                "check_length": 256,
                "repeats": 1,
                "max_arms": 2,
            }
        )  # noqa: E501
        try:
            rows = part(small, device).data["rows"]
        except Exception as error:  # noqa: BLE001
            import traceback

            traceback.print_exc()
            print(f"SMOKE_FAIL {args.part}: {type(error).__name__}: {error}"[:600], flush=True)
            return 3
        if not rows:
            print(f"SMOKE_FAIL {args.part}: the tiny shape produced no row", flush=True)
            return 3
        print(f"SMOKE_OK {args.part}: {len(rows)} rows at 256 tokens", flush=True)
    part(args, device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
