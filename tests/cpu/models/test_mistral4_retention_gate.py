"""The retention gate of Mistral4's split checkpoint: its byte arithmetic at the entry's real shapes, its plan across a
run's steps, and that a layer it refuses takes the full checkpoint with the same logits and gradients."""

import logging
from unittest.mock import patch

import pytest
import torch

from halo.distributed.expert_parallel.families.mistral4 import install_mistral4_split_checkpoint
from halo.distributed.expert_parallel.families.mistral4_retention import (
    DEFAULT_MARGIN_BYTES,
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


def test_no_device_reading_leaves_the_layers_own_budget_to_decide():
    gate = RetentionGate(3)
    assert gate.begin_forward(10**12, 100, torch.device("cpu")) == 3
    assert all(gate.retains(layer) for layer in range(3))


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
