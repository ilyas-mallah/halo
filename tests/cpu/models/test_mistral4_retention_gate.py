"""The retention gate of Mistral4's split checkpoint: its byte arithmetic at the entry's real shapes, its plan across a
run's steps, and that a layer it refuses takes the full checkpoint with the same logits and gradients."""

import logging
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from halo.distributed.expert_parallel.families.mistral4 import (
    _split_checkpoint,
    install_mistral4_split_checkpoint,
)
from halo.distributed.expert_parallel.families.mistral4_retention import (
    DEFAULT_MARGIN_BYTES,
    DEFAULT_SPLIT_CHECKPOINT_MIB,
    GATE_UP_ROW_SKEW,
    GIB,
    DeviceMemory,
    RetentionGate,
    estimated_expert_rows,
    gate_up_bytes,
    headroom_bytes,
    layers_that_fit,
)
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from tests.cpu.models.test_mistral4_packed_isolation import _ep_model, _packed_inputs

# The entry's row at 6144x8 on EP8: 6144 tokens a rank, 128 experts over 8 ranks (16 each), top 4, hidden 4096,
# 32 heads of qk 128 and v 128, gate_up [E, 4096, 4096], 36 layers, bf16 (reports/2026-12-05-fanout-1 and -2).
TOKENS, TOP_K, EP, LOCAL, EXPERTS, HIDDEN, LAYERS, WIDTH = 6144, 4, 8, 16, 128, 4096, 36, 4096
ATTENTION = TOKENS * (32 * (2 * 128 + 128) + 3 * HIDDEN) * 2
TOTAL = int(268.6 * GIB)
# The wrapper's own arithmetic (``_split_checkpoint``): a layer retains its attention estimate plus its gate-up output
# when that fits the layer's share of the budget, and the share is the budget over the layer count.
PER_TOKEN = (32 * (2 * 128 + 128) + 3 * HIDDEN) * 2
SHARE = DEFAULT_SPLIT_CHECKPOINT_MIB * 2**20 // LAYERS
# The first token count whose attention estimate alone reaches the share, so retention can add nothing above it.
THRESHOLD = -(-SHARE // PER_TOKEN)


def test_the_bytes_at_the_real_shapes():
    rows = estimated_expert_rows(TOKENS, TOP_K, EP, LOCAL, EXPERTS)
    # Balanced, 24,576 rows (1,536 an expert); the skew leaves room for the 29.7 k a rank received on the first run.
    assert rows == int(24_576 * GATE_UP_ROW_SKEW) == 30_720 > 29_700
    assert ATTENTION == 301_989_888
    assert gate_up_bytes(rows, WIDTH, 2) == 251_658_240
    per_layer = ATTENTION + gate_up_bytes(rows, WIDTH, 2)
    assert per_layer == 553_648_128
    assert per_layer * LAYERS == 19_931_332_608


@pytest.mark.parametrize(
    ("headroom_gib", "expected"),
    [(8.0, 0), (8.5, 0), (8.53, 1), (17.0, 17), (16.95, 17), (26.5, 35), (26.6, 36), (400.0, 36)],
)
def test_layers_that_fit_after_the_margin(headroom_gib, expected):
    per_layer = 553_648_128
    assert layers_that_fit(per_layer, LAYERS, int(headroom_gib * GIB), DEFAULT_MARGIN_BYTES) == expected


def test_nothing_fits_below_the_margin_or_on_a_degenerate_layer():
    assert layers_that_fit(1, LAYERS, DEFAULT_MARGIN_BYTES, DEFAULT_MARGIN_BYTES) == 0
    assert layers_that_fit(1, LAYERS, -5, DEFAULT_MARGIN_BYTES) == 0
    assert layers_that_fit(0, LAYERS, 100 * GIB, DEFAULT_MARGIN_BYTES) == 0


def test_headroom_leaves_out_what_lives_outside_the_allocator():
    # 6 GiB of context and communication buffers sit outside the allocator: total - free - reserved.
    memory = DeviceMemory(free=30 * GIB, total=100 * GIB, reserved=64 * GIB, peak_reserved=0)
    assert headroom_bytes(memory, baseline_peak_reserved=80 * GIB) == (100 - 6 - 80) * GIB


class _Device:
    """A fake allocator: it peaked at ``peak`` bytes on the full-checkpoint step and has ``headroom`` bytes beyond it,
    with nothing outside the allocator."""

    def __init__(self, headroom_gib: float = 0.0, peak_gib: float = 80.0):
        self.peak = int(peak_gib * GIB)
        self.headroom = int(headroom_gib * GIB)

    def __call__(self, device):
        return DeviceMemory(
            free=self.headroom, total=self.peak + self.headroom, reserved=self.peak, peak_reserved=self.peak
        )


def test_the_first_steps_and_a_new_size_run_the_full_checkpoint_and_measure(caplog):
    gate = RetentionGate(LAYERS, memory=_Device(17.0))
    cpu = torch.device("cpu")
    per_layer = 553_648_128
    caplog.set_level(logging.INFO)
    plans = []
    for _ in range(4):
        plans.append(gate.begin_forward(per_layer, TOKENS, cpu))
        gate.observe_backward_end()
    # Steps 1 and 2 warm up and measure; step 3 plans from the step-2 peak: (17 - 8) GiB over 0.5156 GiB is 17 layers.
    assert plans == [0, 0, 17, 17]
    assert [layer for layer in range(LAYERS) if gate.retains(layer)] == list(range(19, 36))
    # A retained step records no peak: the baseline a later step plans from stays the full-checkpoint one.
    assert gate._baseline_peaks == {TOKENS: 80 * GIB}
    lines = [r.getMessage() for r in caplog.records if "retention gate" in r.getMessage()]
    assert len(lines) == 2, lines
    assert lines[0].startswith("Mistral4 retention gate: full checkpoint")
    assert "the last 17 of 36 layers retain" in lines[1] and "margin 8.00 GiB" in lines[1]
    # Another token count has no baseline, so it falls back for a step and measures.
    assert gate.begin_forward(per_layer, TOKENS - 1, cpu) == 0


def test_a_step_that_does_not_fit_falls_back_in_one_line(caplog):
    gate = RetentionGate(LAYERS, memory=_Device(7.9))
    cpu = torch.device("cpu")
    caplog.set_level(logging.INFO)
    for _ in range(6):
        gate.begin_forward(553_648_128, TOKENS, cpu)
        gate.observe_backward_end()
    assert gate.retained_layers == 0
    assert not any(gate.retains(layer) for layer in range(LAYERS))
    # The same decision logs once, not once a step.
    assert len([r for r in caplog.records if "retention gate" in r.getMessage()]) == 2


def _plan(headroom_gib: float, per_layer: int = 553_648_128, tokens: int = TOKENS) -> int:
    """The gate's own plan for a ``tokens`` step, after the two measuring steps, with ``headroom_gib`` free beyond its
    full-checkpoint peak."""
    cpu, gate = torch.device("cpu"), RetentionGate(LAYERS, memory=_Device(headroom_gib))
    for _ in range(2):
        gate.begin_forward(per_layer, tokens, cpu)
        gate.observe_backward_end()
    return gate.begin_forward(per_layer, tokens, cpu)


class _RetainedAttention:
    """The attention of a layer at the entry's shapes whose retained path ends the test: reached only if the layer
    retained, which above the per-layer share it must not."""

    num_heads, qk_head_dim, v_head_dim = 32, 128, 128

    def __call__(self, *args, **kwargs):
        raise AssertionError("a layer at or above the per-layer share took the retained path")


def _stub_layer():
    """One decoder layer of the entry: hidden 4096, 32 heads of qk and v 128, top 4 over EP8 with 16 of 128 experts a
    rank, gate_up_proj writing 4096 columns a row (the shapes the existing tests read as 528 MiB a layer at 6144)."""
    mlp = SimpleNamespace(top_k=TOP_K, ep_size=EP, experts_per_rank=LOCAL, num_experts=EXPERTS)
    mlp.gate_up_proj = torch.zeros(0, WIDTH)
    return SimpleNamespace(
        hidden_size=HIDDEN,
        self_attn=_RetainedAttention(),
        mlp=mlp,
        input_layernorm=lambda value: value,
        post_attention_layernorm=lambda value: value,
    )


def _passthrough(layer, hidden_states):
    return hidden_states


def _checkpoint(function, *args):
    """Stands in for the reentrant checkpoint: it runs the function, so the wrapper's two paths stay distinguishable."""
    return function(*args)


def test_the_per_layer_share_switches_retention_at_the_threshold():
    """Below the share a layer retains up to 24576/36 MiB, at 14,564 tokens and above the share alone turns every layer
    back to the full checkpoint, and the plan's own count does not matter."""
    assert SHARE == 715_827_882 and SHARE / GIB < 0.667
    assert THRESHOLD == 14_564 and THRESHOLD <= 14_567
    cpu = torch.device("cpu")
    # Below the share, with memory to spare (the stack job's 41.8 to 46.5 GiB), the plan retains every layer and each
    # layer's bytes are its attention estimate plus its gate-up output, under the share.
    per_layer = ATTENTION + gate_up_bytes(estimated_expert_rows(TOKENS, TOP_K, EP, LOCAL, EXPERTS), WIDTH, 2)
    assert per_layer == 553_648_128 and per_layer < SHARE
    assert _plan(46.5, per_layer) == LAYERS

    # At and above the threshold (14,564 by the arithmetic, the report's "about 14,567") one layer's attention estimate
    # reaches the whole share. Ample memory still has the plan count all 36 layers, and every one of them is turned
    # back to the full checkpoint without an exception.
    layer = _stub_layer()
    for tokens in (THRESHOLD, 14_567):
        assert tokens * PER_TOKEN >= SHARE
        gate = RetentionGate(LAYERS, memory=_Device(46.5))
        for _ in range(2):
            gate.begin_forward(tokens * PER_TOKEN, tokens, cpu)
            gate.observe_backward_end()
        budget = DEFAULT_SPLIT_CHECKPOINT_MIB * 2**20
        hidden = torch.zeros(1, tokens, HIDDEN, dtype=torch.bfloat16)
        function = partial(_passthrough, layer)
        splits = [_split_checkpoint(layer, index, gate, budget, _checkpoint) for index in range(LAYERS)]
        assert all(split(function, hidden) is hidden for split in splits)
        assert gate.retained_layers == LAYERS and gate.retains(LAYERS - 1)

    # One token under the threshold the guard lets the layer through, so the retained path runs (and this stub fails).
    # The third call is the plan the split would have taken: two steps measure, the third decides.
    under = THRESHOLD - 1
    assert under * PER_TOKEN < SHARE
    gate = RetentionGate(LAYERS, memory=_Device(46.5))
    for _ in range(3):
        gate.begin_forward(under * PER_TOKEN, under, cpu)
        gate.observe_backward_end()
    assert gate.retains(LAYERS - 1)
    split = _split_checkpoint(layer, LAYERS - 1, gate, DEFAULT_SPLIT_CHECKPOINT_MIB * 2**20, _checkpoint)
    with pytest.raises(AssertionError, match="retained path"):
        split(partial(_passthrough, layer), torch.zeros(1, under, HIDDEN, dtype=torch.bfloat16))


def test_retention_shrinks_as_the_free_memory_falls_and_never_passes_the_budget():
    """Free memory is the only input that moves the count: fewer layers as it falls, none at the margin, and never more
    than the headroom less the margin holds."""
    per_layer = 553_648_128
    headrooms = [46.5, 30.0, 20.0, 14.0, 12.0, 8.0]
    plans = [_plan(headroom, per_layer) for headroom in headrooms]
    assert plans[0] == LAYERS, plans
    assert plans[-1] == 0, plans
    assert plans == sorted(plans, reverse=True), plans
    for headroom, layers in zip(headrooms, plans, strict=True):
        assert layers * per_layer <= int(headroom * GIB) - DEFAULT_MARGIN_BYTES, (headroom, layers)
    # 14 GiB of headroom is the retention-only arm of job 2: a fifth of the layers, where 46.5 GiB keeps them all.
    assert 0 < plans[headrooms.index(14.0)] < plans[0]


@pytest.mark.parametrize(
    ("outside_gib", "baseline_gib"),
    [(0.0, 217.9), (6.0, 244.0), (0.0, 251.91), (0.0, 265.0), (0.0, 268.6)],
)
def test_a_retained_step_never_plans_past_the_device_less_the_margin(outside_gib, baseline_gib):
    """Whatever the allocator reports, the retained bytes a step plans stay inside total - outside - margin, or nothing
    retains at all where one layer no longer fits the room."""
    outside, baseline = int(outside_gib * GIB), int(baseline_gib * GIB)
    total = TOTAL
    free = total - outside - baseline  # the allocator holds everything but the context and its buffers

    def memory(device):
        return DeviceMemory(free=free, total=total, reserved=baseline, peak_reserved=baseline)

    cpu, per_layer = torch.device("cpu"), 553_648_128
    gate = RetentionGate(LAYERS, memory=memory)
    for _ in range(2):
        gate.begin_forward(per_layer, TOKENS, cpu)
        gate.observe_backward_end()
    layers = gate.begin_forward(per_layer, TOKENS, cpu)
    headroom = headroom_bytes(memory(cpu), baseline)
    assert headroom == total - outside - baseline
    if layers:
        assert baseline + layers * per_layer <= total - outside - DEFAULT_MARGIN_BYTES, (outside_gib, baseline_gib)
    else:
        # The full-checkpoint step already peaks within a layer's bytes of the margin, so nothing may retain.
        assert headroom - DEFAULT_MARGIN_BYTES < per_layer


def _run(model, input_ids, position_ids):
    model.zero_grad(set_to_none=True)
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    attn = model.model.layers[0].self_attn
    with patch.object(attn, "forward", wraps=attn.forward) as attention:
        logits = model(input_ids=input_ids, position_ids=position_ids, use_cache=False).logits
        logits.float().square().mean().backward()
    grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    return logits.detach(), grads, attention.call_count


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("retained_layers", [0, 1, 2], ids=["fallback", "last-layer", "all"])
def test_the_gate_matches_the_full_checkpoint_in_logits_and_grads(dtype, retained_layers):
    model = _ep_model(dtype)
    input_ids, position_ids = _packed_inputs((5, 4, 3))
    base_logits, base_grads, base_calls = _run(model, input_ids, position_ids)

    # A budget big enough for the tiny layers' own check and no margin: the reading decides how many layers retain.
    device = _Device()
    gate = install_mistral4_split_checkpoint(model, 2**30, margin_bytes=0, memory=device)
    assert gate is not None
    for step in range(3):
        if step == 2:
            # Room for ``retained_layers`` layers and half of the next.
            device.headroom = gate.per_layer_bytes * retained_layers + gate.per_layer_bytes // 2
        logits, grads, calls = _run(model, input_ids, position_ids)
        gate.observe_backward_end()
        torch.testing.assert_close(logits, base_logits, rtol=0, atol=0)
        torch.testing.assert_close(grads, base_grads, rtol=0, atol=0)
        # The first two steps measure on the full checkpoint; the third retains the last layers the reading fits. A
        # retained layer runs its attention once instead of twice, and the probed layer is the first of two.
        assert gate.retained_layers == (retained_layers if step == 2 else 0)
        assert calls == base_calls - int(gate.retains(0))
    assert gate.retains(1) == (retained_layers >= 1)


def test_a_forward_without_grad_plans_nothing():
    model = _ep_model(torch.float32)
    gate = install_mistral4_split_checkpoint(model, 2**30, memory=_Device(1000.0))
    assert gate is not None
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    input_ids, position_ids = _packed_inputs((5, 4, 3))
    with torch.no_grad():
        model(input_ids=input_ids, position_ids=position_ids, use_cache=False)
    assert gate.step == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
