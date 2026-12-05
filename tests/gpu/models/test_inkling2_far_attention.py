#!/usr/bin/env python
"""Far-key attention of Inkling 2's full layers on FlashAttention-3, against the dense fp64 attention over every key.

One full layer at Inkling-2-Mini's shape (24 heads over 8 KV heads of 128, relative extent 1,024, a sink per query), in
bf16, forward and backward: the output and the gradients of query, key, value, relative logits and sinks of the split
call (near keys on FlexAttention, far keys on FlashAttention-3, merged) are no further from the fp64 attention than the
unsplit FlexAttention call's, at one far query (``E + 1``), a few tiles (``E + 129``), three extents and a tile edge
(``3E + 7``), 4,096 tokens at batch 2 and 16,384 tokens. A kit row reaches the attention with no padding mask and
splits; a packed or padded row does not. One layer at 16,384 tokens peaks within a bound above the unsplit call. The
kernel resolves on this Hopper device, and every other architecture says loudly that the far keys stay on
FlexAttention."""

import importlib
import inspect
import logging
import sys
from contextlib import contextmanager

import torch

from halo.models.attention import inkling2_far_attention as far
from halo.models.attention import inkling2_relative_flex as flex_module
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = torch.device("cuda")
HEADS, KV_HEADS, WIDTH, EXTENT = 24, 8, 128, 1024
SCALE = WIDTH**-0.5
# The split may carry more rounding than the unsplit call (the near output is rounded to bf16 before it is weighted),
# not more than twice the unsplit call's own distance from fp64 plus this.
ROUNDING_ALLOWANCE = 2e-3
ABSOLUTE_CEILING = 5e-2
# Extra bytes one split layer may hold at its peak over the unsplit layer at 16,384 tokens: the merge's fp32 temporaries
# (about three planes of ``batch * heads * length * width * 4`` bytes, 0.6 GiB) and the zero padded gradients.
PEAK_EXTRA_GIB = 3.0

# (batch, length): ``E + 1`` has one far query, ``E + 129`` crosses FlexAttention's 128-token tile once, ``3E + 7`` is
# off the tile edge.
CASES = ((2, EXTENT + 1), (2, EXTENT + 129), (2, 3 * EXTENT + 7), (2, 4096), (1, 16384))
NAMES = ("output", "query", "key", "value", "relative", "sinks")


@contextmanager
def _split(enabled: bool):
    """The split on at every length past the extent, or off at every length; the minimum length is the module's own
    decision and the probe sets it, so the test pins it either way."""
    previous = far.MIN_LENGTH_IN_EXTENTS
    far.MIN_LENGTH_IN_EXTENTS = 0 if enabled else 10**9
    try:
        yield
    finally:
        far.MIN_LENGTH_IN_EXTENTS = previous


@contextmanager
def _counting_merges():
    """The number of far merges the attention call makes inside the body, read from the returned list."""
    calls = []
    original = flex_module.merge_near_far

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    flex_module.merge_near_far = counted
    try:
        yield calls
    finally:
        flex_module.merge_near_far = original


def _inputs(batch: int, length: int, seed: int) -> dict[str, torch.Tensor]:
    """bf16 inputs in the layouts the model hands over: the relative logits as ``[batch, length, heads, extent]`` whose
    transpose the attention reads."""
    generator = torch.Generator(device=DEV).manual_seed(seed)

    def randn(*shape):
        return torch.randn(*shape, device=DEV, dtype=torch.bfloat16, generator=generator)

    return {
        "query": randn(batch, HEADS, length, WIDTH),
        "key": randn(batch, KV_HEADS, length, WIDTH),
        "value": randn(batch, KV_HEADS, length, WIDTH),
        "relative": randn(batch, length, HEADS, EXTENT),
        "sinks": randn(batch, HEADS, length, 1),
        "grad_out": randn(batch, length, HEADS, WIDTH),
    }


def _attend(inputs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """The model's attention call and its gradients under ``sum(out * grad_out)``."""
    leaves = {name: t.detach().clone().requires_grad_() for name, t in inputs.items() if name != "grad_out"}
    out, _ = flex_module.inkling2_relative_flex_attention(
        None,
        leaves["query"],
        leaves["key"],
        leaves["value"],
        None,
        SCALE,
        position_bias=leaves["relative"].transpose(1, 2),
        sinks=leaves["sinks"],
    )
    (out.double() * inputs["grad_out"].double()).sum().backward()
    return out.detach(), {name: leaf.grad for name, leaf in leaves.items()}


def _dense_fp64(inputs: dict[str, torch.Tensor], chunk: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Inkling 2's attention in fp64 over every key, the way upstream's eager path builds it (the relative logit at each
    key's distance, zero at or past the extent, then the sink column), in blocks of ``chunk`` queries so a 16,384 row
    holds no full score plane. Returns the output and the gradients under ``sum(out * grad_out)``."""
    leaves = {name: t.detach().double().requires_grad_() for name, t in inputs.items() if name != "grad_out"}
    query, key, value, relative, sinks = (leaves[name] for name in NAMES[1:])
    batch, length = query.shape[0], query.shape[2]
    group = HEADS // KV_HEADS
    out = torch.empty(batch, length, HEADS, WIDTH, device=DEV, dtype=torch.float64)
    for start in range(0, length, chunk):
        end = min(start + chunk, length)
        distance = torch.arange(start, end, device=DEV)[:, None] - torch.arange(end, device=DEV)[None, :]
        keys = key[:, :, :end].repeat_interleave(group, dim=1)
        values = value[:, :, :end].repeat_interleave(group, dim=1)
        scores = torch.matmul(query[:, :, start:end], keys.transpose(2, 3)) * SCALE
        index = distance.clamp(0, EXTENT - 1)[None, None].expand(batch, HEADS, -1, -1)
        bias = relative[:, start:end].transpose(1, 2).gather(-1, index)
        scores = (scores + bias.masked_fill((distance < 0) | (distance >= EXTENT), 0.0)).masked_fill(
            distance < 0, float("-inf")
        )
        probs = torch.softmax(torch.cat([scores, sinks[:, :, start:end]], dim=-1), dim=-1)[..., :-1]
        block = torch.matmul(probs, values).transpose(1, 2)
        (block * inputs["grad_out"][:, start:end].double()).sum().backward()
        out[:, start:end] = block.detach()
    return out, {name: leaf.grad for name, leaf in leaves.items()}


def _relative_errors(got_out, got_grads, ref_out, ref_grads) -> dict[str, float]:
    got = {"output": got_out, **got_grads}
    ref = {"output": ref_out, **ref_grads}
    return {name: ((got[name].double() - ref[name]).norm() / ref[name].norm()).item() for name in NAMES}


def check_matches_dense_fp64(batch: int, length: int) -> None:
    inputs = _inputs(batch, length, seed=length)
    reference = _dense_fp64(inputs, chunk=512 if length > 8192 else 1024)
    with _split(False), _counting_merges() as merges:
        unsplit = _relative_errors(*_attend(inputs), *reference)
    assert not merges, "the unsplit call merged a far part"
    with _split(True), _counting_merges() as merges:
        split = _relative_errors(*_attend(inputs), *reference)
    assert len(merges) == 1, f"the split call made {len(merges)} merges, expected 1"
    for name in NAMES:
        log(f"  {batch}x{length} {name}: unsplit {unsplit[name]:.2e}, split {split[name]:.2e}")
        assert split[name] <= 2 * unsplit[name] + ROUNDING_ALLOWANCE, (
            f"{name}: the split call is {split[name]:.2e} from fp64, the unsplit call {unsplit[name]:.2e}"
        )
        assert split[name] < ABSOLUTE_CEILING, f"{name}: the split call is {split[name]:.2e} from fp64"
    del inputs, reference
    torch.cuda.empty_cache()


def check_kit_row_takes_the_split(length: int = 4096, batch: int = 2) -> None:
    """The kit joins whole conversations into one row of exactly ``length`` tokens, with no padding and ``arange``
    positions, so the padding mask upstream builds for it is all ones and the attention interface hands over None."""
    kernel = far.resolve_far_kernel(torch.cuda.get_device_capability()[0])
    assert kernel is not None, "no far kernel on this device"
    ones = torch.ones(batch, length, dtype=torch.long, device=DEV)
    kit_mask = flex_module.inkling2_relative_flex_mask(batch, length, length, attention_mask=ones)
    assert kit_mask is None, f"a kit row reaches the attention with a mask of shape {tuple(kit_mask.shape)}"
    padded = ones.clone()
    padded[0, :5] = 0
    assert flex_module.inkling2_relative_flex_mask(batch, length, length, attention_mask=padded) is not None

    query = torch.zeros(batch, HEADS, length, WIDTH, device=DEV, dtype=torch.bfloat16)
    arange = torch.arange(length, device=DEV).unsqueeze(0).expand(batch, -1)
    with _split(True):
        plan = {"sliding_window": None, "padded": False, "kernel": kernel}
        assert far.far_split_plan(query, EXTENT, position_ids=arange, **plan), "a kit row does not split"
        packed = arange.clone()
        packed[:, length // 2 :] -= length // 2
        assert not far.far_split_plan(query, EXTENT, position_ids=packed, **plan), "a packed row splits"
        assert not far.far_split_plan(query, EXTENT, position_ids=arange, **{**plan, "padded": True})
        assert not far.far_split_plan(query, EXTENT, position_ids=arange, **{**plan, "sliding_window": EXTENT})
        assert not far.far_split_plan(query.float(), EXTENT, position_ids=arange, **plan), "fp32 splits"
    with _split(False):
        assert not far.far_split_plan(query, EXTENT, position_ids=arange, **plan)
    log(f"  default minimum length: {far.MIN_LENGTH_IN_EXTENTS} extents")


def check_peak_memory_of_one_layer(length: int = 16384) -> None:
    inputs = _inputs(1, length, seed=7)
    peaks = {}
    for label, enabled in (("unsplit", False), ("split", True)):
        with _split(enabled):
            _attend(inputs)  # compile and load kernels outside the measured call
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            _attend(inputs)
            torch.cuda.synchronize()
        peaks[label] = (torch.cuda.max_memory_allocated() - base) / 2**30
    log(f"  {length} tokens, one layer: unsplit peaks {peaks['unsplit']:.2f} GiB, split {peaks['split']:.2f} GiB")
    assert peaks["split"] - peaks["unsplit"] <= PEAK_EXTRA_GIB, (
        f"the split layer peaks {peaks['split'] - peaks['unsplit']:.2f} GiB above the unsplit layer"
    )
    del inputs
    torch.cuda.empty_cache()


class _Records(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.messages: list[tuple[int, str]] = []

    def emit(self, record):
        self.messages.append((record.levelno, record.getMessage()))


def check_off_states_are_loud() -> None:
    """Every architecture but Hopper keeps the far keys on FlexAttention and says so once; Hopper with no
    ``flash_attn_interface`` warns."""
    logger = logging.getLogger(far.__name__)
    records = _Records()
    logger.addHandler(records)
    previous_level = logger.level
    logger.setLevel(logging.DEBUG)
    try:
        for major in (8, 10, 12):
            far.resolve_far_kernel.cache_clear()
            records.messages.clear()
            assert far.resolve_far_kernel(major) is None, f"SM{major}0 resolved a far kernel"
            assert any(f"off on SM{major}0" in text for _, text in records.messages), (
                f"SM{major}0 is off with no log line: {records.messages}"
            )
        far.resolve_far_kernel.cache_clear()
        records.messages.clear()
        saved = sys.modules.get("flash_attn_interface")
        sys.modules["flash_attn_interface"] = None  # an import of it raises ImportError
        try:
            assert far.resolve_far_kernel(9) is None
        finally:
            if saved is None:
                del sys.modules["flash_attn_interface"]
            else:
                sys.modules["flash_attn_interface"] = saved
        assert any(level >= logging.WARNING and "flash_attn_interface" in text for level, text in records.messages), (
            f"Hopper without the interface is off with no warning: {records.messages}"
        )
    finally:
        logger.removeHandler(records)
        logger.setLevel(previous_level)
        far.resolve_far_kernel.cache_clear()


def check_the_interface_and_the_warm_up() -> None:
    flash_attn_interface = importlib.import_module("flash_attn_interface")  # as the adapter imports it

    for name in ("_flash_attn_forward", "_flash_attn_backward"):
        op = getattr(flash_attn_interface, name)
        log(f"  {name}{inspect.signature(op)}")
    major = torch.cuda.get_device_capability()[0]
    far.resolve_far_kernel.cache_clear()
    kernel = far.resolve_far_kernel(major)
    assert kernel is not None and kernel.name == "flash_attn_3", f"the far kernel of SM{major}0 is {kernel}"
    assert kernel.supports(torch.bfloat16, WIDTH) and not kernel.supports(torch.float32, WIDTH)
    far.warm_far_attention(kernel, HEADS, KV_HEADS, WIDTH, torch.bfloat16, DEV)


@gpu_test_main(exact_world_size=1, prefix="inkling2_far_attention", partial_state=False)
def run(ctx) -> dict:
    major = torch.cuda.get_device_capability()[0]
    if major != 9:
        log(f"SKIP: the far kernel is FlashAttention-3, which needs a Hopper GPU (this one is SM{major}0)")
        sys.exit(0)
    checks: dict[str, bool] = {}
    record_check(checks, "interface_and_warm_up", check_the_interface_and_the_warm_up)
    for batch, length in CASES:
        record_check(
            checks,
            f"matches_dense_fp64_{batch}x{length}",
            lambda b=batch, n=length: check_matches_dense_fp64(b, n),
        )
    record_check(checks, "kit_row_takes_the_split", check_kit_row_takes_the_split)
    record_check(checks, "peak_memory_of_one_layer", check_peak_memory_of_one_layer)
    record_check(checks, "off_states_are_loud", check_off_states_are_loud)
    return {"checks": checks}


if __name__ == "__main__":
    run()
