"""``gradient_checkpointing_plan: auto``: the per-layer prediction at the rows' token bound, the kept-layer choice,
policy switch, refusals, consensus and record. Exact live bytes come from a ``TorchDispatchMode`` ledger, the CPU
stand-in for ``torch.cuda.memory_allocated``, and its op count stands in for recompute time."""

import ast
import dataclasses
import functools
import gc
import json
import logging
import os
import sys
import weakref
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from datasets import Dataset, DatasetDict
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_map
from transformers import Qwen3Config, Qwen3ForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM
from transformers.modeling_layers import GradientCheckpointingLayer
from trl import SFTConfig

from halo.callbacks import gradient_checkpointing_plan as plan_callback
from halo.callbacks.gradient_checkpointing_plan import (
    GradientCheckpointingPlanCallback,
    MemoryReader,
    StepMemoryProbe,
    agree_plan,
    build_gradient_checkpointing_plan_callback,
    build_plan_context,
    build_plan_fingerprint,
    install_token_bound_guard,
    restore_kept_cap,
    save_gradient_checkpointing_plan,
    step_memory_across_ranks,
)
from halo.checkpoint.format import RUN_PLAN_FILE
from halo.distributed.parallelism_config import ParallelismConfig
from halo.entrypoints import script as script_entry
from halo.entrypoints.script import ScriptContext, configure_balancing_and_build_callbacks
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.gradient_checkpointing_plan import (
    DENSE_BUDGET_FRACTION,
    GradientCheckpointingPlan,
    PlanContext,
    StepMemory,
    apply_checkpointing_policy,
    keep_order,
    kept_layer_bytes,
    plan_budget_bytes,
    plan_layers,
    predict_peak,
    price_at_token_bound,
    refusal_reasons,
    resolve_kept_cap,
    resolve_kept_layers,
)
from halo.models.moe.router_aux_gradient import install_router_aux_gradient
from tests.common.gloo import run_gloo_ranks
from tests.common.repo import load_script_module
from tests.common.tiny_models import (
    TINY_BAILING_LING3_MLA_FAMILY,
    TINY_BAILING_RING_FAMILY,
    TINY_DENSE_ATTENTION_FAMILIES,
    TINY_DENSE_FAMILIES,
    TINY_MOE_FAMILIES,
    TINY_MOE_VLM_FAMILIES,
    TINY_QWEN3_VL_FAMILY,
    TINY_SLIDING_DENSE_FAMILIES,
    TINY_UNWRAPPED_MOE_FAMILY,
    tiny_family_model,
)

LAYERS = 8
WORLD = 4
VOCAB = 4096
SEQ = 512
FINGERPRINT = {"model": "tiny", "max_length": SEQ, "world_size": WORLD}
ALL = frozenset(range(LAYERS))
# Every layer kept (no checkpointing), half, alternate, one: the shapes a per-layer plan takes.
POLICIES = {"none": ALL, "front": frozenset(range(4)), "odd": frozenset(range(1, LAYERS, 2)), "one": frozenset({5})}
# Above any tiny step's peak: the allocator peak a transient allocation leaves before the measured step.
SPIKE_BYTES = 256 * 2**20
# The Bailing remote code checkpoints at the model level, so no plan applies.
ROSTER = {
    **{f"moe/{name}": family for name, family in TINY_MOE_FAMILIES.items()},
    **{f"vlm/{name}": family for name, family in TINY_MOE_VLM_FAMILIES.items()},
    **{f"dense/{name}": family for name, family in TINY_DENSE_FAMILIES.items()},
    **{f"sliding/{name}": family for name, family in TINY_SLIDING_DENSE_FAMILIES.items()},
    **{f"attn/{name}": family for name, family in TINY_DENSE_ATTENTION_FAMILIES.items()},
    "moe/mixtral": TINY_UNWRAPPED_MOE_FAMILY,
    "moe/bailing_ring": TINY_BAILING_RING_FAMILY,
    "moe/bailing_ling3_mla": TINY_BAILING_LING3_MLA_FAMILY,
    "vlm/qwen3_vl": TINY_QWEN3_VL_FAMILY,
}
MODEL_LEVEL_CHECKPOINTING = {"moe/bailing_moe", "moe/bailing_ring", "moe/bailing_ling3_mla"}


class _LiveBytes(TorchDispatchMode):
    """Exact live bytes of every op output (released by storage weakref), and the ops run, a deterministic clock."""

    def __init__(self):
        super().__init__()
        self.live, self.cur, self.peak, self.ops = {}, 0, 0, 0

    def _add(self, t):
        if isinstance(t, torch.Tensor):
            storage = t.untyped_storage()
            key = storage.data_ptr()
            if key not in self.live and storage.nbytes():
                self.live[key] = storage.nbytes()
                self.cur += storage.nbytes()
                self.peak = max(self.peak, self.cur)
                weakref.finalize(storage, self._free, key)

    def _free(self, key):
        self.cur -= self.live.pop(key, 0)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops += 1
        out = func(*args, **(kwargs or {}))
        tree_map(self._add, out)
        return out

    def reset_peak(self):
        self.peak = self.cur


def _reader(tracker: _LiveBytes) -> MemoryReader:
    # The ledger has no caching allocator, so reserved equals allocated.
    return MemoryReader(
        lambda: tracker.cur,
        lambda: tracker.peak,
        lambda: tracker.peak,
        tracker.reset_peak,
        lambda: 0,
        lambda: tracker.ops,
        lambda start, end: end - start,
    )


def test_probe_prices_a_non_reentrant_checkpoint_with_keyword_hidden_states(monkeypatch):
    class KeywordLayer(GradientCheckpointingLayer):
        def forward(self, *, hidden_states):
            return hidden_states.sin()

    layer = KeywordLayer()
    layer.gradient_checkpointing = True
    layer._gradient_checkpointing_func = functools.partial(torch.utils.checkpoint.checkpoint, use_reentrant=False)
    monkeypatch.setattr(plan_callback, "plan_layers", lambda _: [layer])
    hidden = torch.randn(2, 65, 16, requires_grad=True)
    tracker = _LiveBytes()
    probe = StepMemoryProbe(layer, _reader(tracker))
    try:
        with tracker:
            layer(hidden_states=hidden).sum().backward()
    finally:
        reading = probe.close()

    assert reading is not None
    assert reading.tokens == 130
    assert reading.layer_input_bytes == hidden.untyped_storage().nbytes()
    torch.testing.assert_close(hidden.grad, hidden.detach().cos(), rtol=0, atol=0)


def _tiny(kind: str, layers: int = LAYERS):
    """``hybrid`` interleaves dense MLP layers with MoE layers, so layers keep different activation sets.
    ``nemotron_h`` is the family's own six layer Mamba, MoE and attention mix, with no dropout and no cache, as the SFT
    trainer runs it: a cache sends an unchecked Mamba layer down the decoding path."""
    torch.manual_seed(0)
    if kind == "nemotron_h":
        overrides = {"vocab_size": VOCAB, "hidden_dropout": 0.0, "attention_dropout": 0.0, "use_cache": False}
        return tiny_family_model(TINY_MOE_FAMILIES["nemotron_h"], overrides=overrides).train()
    common = {
        "vocab_size": VOCAB,
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": layers,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "max_position_embeddings": 2048,
        "tie_word_embeddings": False,
        "attn_implementation": "sdpa",
    }
    if kind == "dense":
        return Qwen3ForCausalLM(Qwen3Config(**common)).train()
    extra = {"router_aux_loss_coef": 0.01, "output_router_logits": True} if kind == "moe_aux" else {}
    if kind == "hybrid":
        extra = {"mlp_only_layers": list(range(0, layers, 2)), "intermediate_size": 1024}
    return Qwen3MoeForCausalLM(
        Qwen3MoeConfig(**{**common, **extra}, moe_intermediate_size=64, num_experts=8, num_experts_per_tok=2)
    ).train()


def _enabled(kind: str, aux_gradient: bool = True):
    """Reentrant where Halo forces it (every MoE), HF's non-reentrant default otherwise. The aux-loss row carries the
    router aux gradient through the reentrant checkpoints, as balancing installs it."""
    model = _tiny(kind)
    reentrant = kind != "dense"
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": reentrant})
    if reentrant:
        model.enable_input_require_grads()
    if kind == "moe_aux" and aux_gradient:
        assert install_router_aux_gradient(model) > 0
    return model


def _grads(model):
    model.zero_grad(set_to_none=True)
    ids = torch.randint(0, VOCAB, (1, SEQ), generator=torch.Generator().manual_seed(1))
    loss = model(input_ids=ids, labels=ids).loss
    loss.backward()
    return loss.item(), {n: p.grad.clone() for n, p in model.named_parameters()}


def _optimizer(model):
    return torch.optim.AdamW(model.parameters(), lr=1e-4, foreach=True)


def _train_step(
    model,
    optimizer,
    tracker: _LiveBytes,
    before_optimizer=None,
    *,
    seed: int = 1,
    batch: int = 1,
    seq: int = SEQ,
    accumulation: int = 1,
    reset_peak: bool = True,
) -> int:
    """One optimizer step in the Trainer's order (``before_optimizer`` where ``on_pre_optimizer_step`` fires)."""
    if reset_peak:
        tracker.reset_peak()
    with tracker:
        for micro in range(accumulation):
            generator = torch.Generator().manual_seed(seed * accumulation + micro)
            ids = torch.randint(0, VOCAB, (batch, seq), generator=generator)
            (model(input_ids=ids, labels=ids).loss / accumulation).backward()
        if before_optimizer is not None:
            before_optimizer()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return tracker.peak


def _measured(kind: str, tracker: _LiveBytes, batch: int = 1, seq: int = SEQ, accumulation: int = 1):
    """Reads the second step, since the first allocates the optimizer's moments. A transient allocation before the
    probe sets the ledger's peak above the step's, and the measured step leaves it to the probe, as production does."""
    model = _enabled(kind)
    optimizer = _optimizer(model)
    _train_step(model, optimizer, tracker, batch=batch, seq=seq, accumulation=accumulation)
    with tracker:
        torch.empty(SPIKE_BYTES, dtype=torch.uint8).fill_(0)
    probe = StepMemoryProbe(model, _reader(tracker))
    _train_step(
        model,
        optimizer,
        tracker,
        probe.mark_backward_end,
        batch=batch,
        seq=seq,
        accumulation=accumulation,
        reset_peak=False,
    )
    reading = probe.close()
    assert reading.peak < SPIKE_BYTES
    return model, optimizer, reading


@pytest.mark.parametrize("kind", ["dense", "moe", "moe_aux", "hybrid"])
def test_one_checkpointed_step_predicts_every_kept_set_and_numerics_do_not_move(kind):
    tracker = _LiveBytes()
    model, optimizer, reading = _measured(kind, tracker)
    assert reading.tokens == SEQ and len(reading.layer_recompute_bytes) == LAYERS
    assert all(us > 0 for us in reading.layer_recompute_us)
    # The measuring step's early-stop-off recompute moves no peak.
    assert _train_step(model, optimizer, tracker) == reading.peak
    for name, kept in POLICIES.items():
        apply_checkpointing_policy(model, kept)
        measured = _train_step(model, optimizer, tracker)
        predicted = predict_peak(reading, kept)
        assert measured <= predicted <= 1.005 * measured, (name, predicted, measured)
    # A switch that never reached the layers would read as full checkpointing.
    apply_checkpointing_policy(model, frozenset())
    assert _train_step(model, optimizer, tracker) < 0.8 * predict_peak(reading, ALL)
    # Every policy replays the same forward, bitwise against a fully checkpointed copy.
    reference = _enabled(kind)
    reference.load_state_dict(model.state_dict())
    loss_full, grads_full = _grads(reference)
    for name, kept in POLICIES.items():
        apply_checkpointing_policy(model, kept)
        loss, grads = _grads(model)
        assert loss == loss_full and all(torch.equal(grads[n], grads_full[n]) for n in grads_full), name


def test_a_hybrid_model_prices_each_layer_kind_at_its_own_bytes_and_time():
    """A dense MLP layer keeps another activation set than a MoE layer, so one price for every layer over-reads half
    of them; the kind that saves more recompute time per byte is kept first."""
    reading = _measured("hybrid", _LiveBytes())[2]
    dense = {kept_layer_bytes(reading, i) for i in range(0, LAYERS, 2)}
    moe = {kept_layer_bytes(reading, i) for i in range(1, LAYERS, 2)}
    assert max(dense) < 0.9 * min(moe) or max(moe) < 0.9 * min(dense), (dense, moe)
    order = keep_order(reading)
    first_kind = order[0] % 2
    assert {i % 2 for i in order[: LAYERS // 2]} == {first_kind}, order
    # A budget for four layers takes the four of the kind that saves the most per byte.
    four = frozenset(order[:4])
    kept, predicted = resolve_kept_layers(reading, predict_peak(reading, four), LAYERS)
    assert kept == four and predicted == predict_peak(reading, four)


@pytest.mark.parametrize("kind", ["dense", "moe"])
def test_the_prediction_holds_under_gradient_accumulation(kind):
    """Each micro-step's backward starts on the gradients it accumulated, so the head phase is read at every
    micro-step's first recompute."""
    tracker = _LiveBytes()
    model, optimizer, reading = _measured(kind, tracker, accumulation=2)
    for name, kept in POLICIES.items():
        apply_checkpointing_policy(model, kept)
        measured = _train_step(model, optimizer, tracker, accumulation=2)
        predicted = predict_peak(reading, kept)
        assert measured <= predicted <= 1.005 * measured, (name, predicted, measured)


@pytest.mark.parametrize("kind", ["dense", "hybrid"])
def test_a_step_shorter_than_the_rows_bound_prices_the_longest_row_the_rows_allow(kind):
    """Unpacked rows vary in length, so the measured step need not be the largest: read at half the bound, the raw
    prediction under-reads a full-length step, and the reading priced at the bound holds it."""
    tracker = _LiveBytes()
    model, optimizer, reading = _measured(kind, tracker, seq=SEQ // 2)
    priced = price_at_token_bound(reading, reading.tokens, SEQ)
    assert priced.tokens == SEQ and priced.static_bytes == reading.static_bytes
    assert price_at_token_bound(reading, reading.tokens, reading.tokens) == reading
    # The gradients do not grow with the rows, yet are priced as if they did: the one over-read.
    gradient_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    under_read = []
    for name, kept in POLICIES.items():
        apply_checkpointing_policy(model, kept)
        measured = _train_step(model, optimizer, tracker, seq=SEQ)
        predicted = predict_peak(priced, kept)
        assert measured <= predicted <= 1.005 * measured + gradient_bytes, (name, predicted, measured)
        under_read.append(predict_peak(reading, kept) < measured)
    assert all(under_read)


def test_short_rows_whose_step_peaks_in_the_optimizer_are_not_over_read():
    """On short rows the optimizer step is the fully checkpointed step's peak. Read apart from the backward windows,
    it floors the prediction without the kept layers stacked on it."""
    tracker = _LiveBytes()
    model, optimizer, reading = _measured("dense", tracker, seq=SEQ // 4)
    assert reading.optimizer_peak == reading.peak > max(reading.head_phase_peak, *reading.layer_backward_peaks)
    for kept in (ALL, POLICIES["odd"]):
        apply_checkpointing_policy(model, kept)
        measured = _train_step(model, optimizer, tracker, seq=SEQ // 4)
        assert measured <= predict_peak(reading, kept) <= 1.005 * measured, kept
    # Stacked on the step's peak, as one backward reading would, every kept byte over-reads.
    stacked = dataclasses.replace(reading, layer_backward_peaks=(reading.peak,) * LAYERS)
    assert predict_peak(stacked, ALL) > 1.02 * measured


def test_aux_loss_row_needs_the_router_gradient_hand_off_to_stay_bitwise():
    """Without the hand-off, full checkpointing loses the aux gradient the off policy keeps."""
    model = _enabled("moe_aux", aux_gradient=False)
    _, grads_full = _grads(model)
    apply_checkpointing_policy(model, ALL)
    _, grads_off = _grads(model)
    router = [n for n in grads_full if n.endswith("gate.weight")]
    assert router and not all(torch.equal(grads_full[n], grads_off[n]) for n in router)


def test_policy_switch_keeps_the_scoped_checkpoint_function_hf_re_enable_drops():
    model = _enabled("moe")
    assert apply_checkpointing_policy(model, POLICIES["odd"]) == LAYERS // 2
    layers = [m for m in model.modules() if isinstance(m, GradientCheckpointingLayer)]
    assert [layer.gradient_checkpointing for layer in layers] == [i % 2 == 0 for i in range(LAYERS)]
    assert all(getattr(layer._gradient_checkpointing_func, "_ep_scoped", False) for layer in layers)
    # HF's own disable installs the bare torch checkpoint (the EP dispatch replay would be gone).
    model.gradient_checkpointing_disable()
    assert not any(getattr(layer._gradient_checkpointing_func, "_ep_scoped", False) for layer in layers)


@pytest.mark.parametrize("name", sorted(ROSTER))
def test_the_plan_counts_and_sets_the_text_decoder_layers_on_every_family(name):
    """A multimodal checkpoint's vision blocks are GradientCheckpointingLayer too and come first in ``modules()``.
    Counted with the decoder layers they would be priced as text layers and kept by index."""
    torch.manual_seed(0)
    model = tiny_family_model(ROSTER[name])
    layers = plan_layers(model)
    if name in MODEL_LEVEL_CHECKPOINTING:
        assert layers == []
        return
    text_layers = model.config.get_text_config().num_hidden_layers
    assert len(layers) == text_layers, [type(layer).__name__ for layer in layers]
    model.gradient_checkpointing_enable()
    others = [
        m for m in model.modules() if isinstance(m, GradientCheckpointingLayer) and not any(m is x for x in layers)
    ]
    for kept in (frozenset(), frozenset(range(text_layers)), frozenset(range(1, text_layers, 2))):
        assert apply_checkpointing_policy(model, kept) == text_layers - len(kept), kept
        assert [layer.gradient_checkpointing for layer in layers] == [i not in kept for i in range(text_layers)]
        assert all(m.gradient_checkpointing for m in others)


def _memory(layers: int = LAYERS, **fields) -> StepMemory:
    base = {
        "peak": 100,
        "head_phase_peak": 90,
        "layer_backward_peaks": (100,) * layers,
        "optimizer_peak": 50,
        "layer_recompute_bytes": (11,) * layers,
        "layer_recompute_us": (5,) * layers,
        "layer_input_bytes": 1,
        "reserved_peak": 100,
        "non_torch_bytes": 0,
        "static_bytes": 40,
        "tokens": 1000,
    }
    return StepMemory(**{**base, **fields})


def test_resolve_kept_layers_takes_the_most_time_per_byte_that_fits_a_reserved_and_non_torch_net_budget():
    step = _memory()
    assert resolve_kept_layers(step, 10**9, LAYERS) == (ALL, predict_peak(step, ALL))
    # Each kept layer adds 10 to the head phase (90) and to the backward windows above it (100). Equal value per byte
    # goes by index: four fit 140, and the last layer, in no window below another, still fits the head phase.
    kept, predicted = resolve_kept_layers(step, 140, LAYERS)
    assert kept == frozenset({0, 1, 2, 3, LAYERS - 1}) and predicted == 140
    assert resolve_kept_layers(step, 99, LAYERS) == (frozenset(), 100)  # nothing fits: full checkpointing
    # The last layer's window holds every other kept layer, never its own extra: the head phase holds all eight.
    assert predict_peak(step, ALL) == max(90 + 80, 100 + 70)
    assert predict_peak(step, {LAYERS - 1}) == 100 and predict_peak(step, {0}) == 110
    # A window that peaks higher stacks only the kept layers below it.
    tall = _memory(layer_backward_peaks=(100, 100, 130, 100, 100, 100, 100, 100))
    assert predict_peak(tall, {0, 1}) == 150 and predict_peak(tall, {2, 3}) == 130 and predict_peak(tall, {3}) == 130
    # A cap bounds the count and never relaxes what the budget needs.
    assert resolve_kept_layers(step, 10**9, 3)[0] == frozenset(range(3))
    assert resolve_kept_layers(step, 120, 3)[0] == frozenset({0, 1, LAYERS - 1})
    assert resolve_kept_layers(step, 10**9, 0)[0] == frozenset()
    # The optimizer step is the same under every policy, so it floors the prediction.
    assert predict_peak(_memory(optimizer_peak=300), ALL) == 300
    assert plan_budget_bytes(step, 1000, ep_group_size=1, expandable_segments=False) == 930
    assert plan_budget_bytes(step, 1000, ep_group_size=8, expandable_segments=False) == 750
    # Expandable segments hold fragmentation flat, so an EP group takes the dense share.
    assert plan_budget_bytes(step, 1000, ep_group_size=8, expandable_segments=True) == 930
    assert plan_budget_bytes(_memory(non_torch_bytes=100), 1000, ep_group_size=1, expandable_segments=False) == 830
    # 25% fragmentation at the measured step: the device holds reserved bytes, so the allocated budget shrinks.
    assert plan_budget_bytes(_memory(reserved_peak=125), 1000, ep_group_size=1, expandable_segments=False) == 744


def test_keep_order_ranks_time_saved_per_kept_byte_and_skips_what_no_longer_fits():
    step = _memory(
        layers=5,
        layer_recompute_bytes=(11, 41, 11, 41, 1),
        layer_recompute_us=(10, 10, 30, 30, 1),
    )
    # Per kept byte (bytes less the 1-byte input): 1.0, 0.25, 3.0, 0.75, and a layer that keeps nothing extra first.
    assert keep_order(step) == [4, 2, 0, 3, 1]
    # 100 leaves 40 of budget: 4 (0), 2 (10), 0 (10) fit, 3 (40) does not, 1 (40) does not either.
    assert resolve_kept_layers(step, 120, 5)[0] == frozenset({4, 2, 0})
    # With 50 more, 3 joins and the greedy keeps scanning past it.
    assert resolve_kept_layers(step, 160, 5)[0] == frozenset({4, 2, 0, 3})


def test_pricing_at_the_bound_scales_what_grows_with_tokens_and_rounds_against_the_plan():
    step = _memory(
        layers=2, head_phase_peak=91, layer_backward_peaks=(101, 70), layer_input_bytes=3, tokens=3, reserved_peak=206
    )
    priced = price_at_token_bound(step, 3, 10)
    # Above the 40 static bytes, up: (91 - 40) * 10 / 3 = 170, (101 - 40) * 10 / 3 = 203.33, (70 - 40) * 10 / 3 = 100.
    assert priced.head_phase_peak == 210 and priced.layer_backward_peaks == (244, 140)
    assert priced.layer_recompute_bytes == (37, 37) and priced.layer_input_bytes == 10
    assert priced.tokens == 10 and priced.static_bytes == 40
    # The step's peak and reserve (the budget's fragmentation ratio), the optimizer step, the recompute times and what
    # sits outside the allocator do not grow.
    unchanged = ("peak", "reserved_peak", "optimizer_peak", "layer_recompute_us", "non_torch_bytes", "static_bytes")
    assert all(getattr(priced, name) == getattr(step, name) for name in unchanged)


def _ep_pricing_worker(rank: int, out_dir: str):
    # Rank 0 fed 1,000 tokens and the others 100; rank 0 also holds the hot expert, so it received 500 bytes of expert
    # activations a layer where each other rank received 100.
    tokens = 1000 if rank == 0 else 100
    local = _memory(tokens=tokens, layer_recompute_bytes=(500 if rank == 0 else 100,) * LAYERS)
    world_min = plan_callback.rank_min([tokens])[0]
    own = step_memory_across_ranks(local, tokens, 1000)
    shared = step_memory_across_ranks(local, world_min, 1000)
    with open(os.path.join(out_dir, f"rank{rank}.json"), "w") as f:
        json.dump({"own": own.layer_recompute_bytes[0], "world_min": shared.layer_recompute_bytes[0]}, f)


def test_an_ep_rank_prices_its_expert_load_from_the_worlds_fewest_tokens(tmp_path):
    """Expert activations follow every rank's tokens. When all four ranks reach the 1,000-token bound the world routes
    4,000 tokens where it routed 1,300, so the hot rank receives about 1,539 bytes: its own tokens, already at the
    bound, price 500, and the world MAX of the cold ranks' readings only 1,000."""
    run_gloo_ranks(_ep_pricing_worker, WORLD, str(tmp_path))
    results = [json.loads((tmp_path / f"rank{r}.json").read_text()) for r in range(WORLD)]
    at_bound = -(-500 * 4000 // 1300)
    assert all(r["own"] == 1000 < at_bound for r in results)
    assert all(r["world_min"] == 5000 >= at_bound for r in results)


_CLEAN = PlanContext(
    num_layers=LAYERS,
    gradient_checkpointing=True,
    every_n_layers_configured=False,
    offload=False,
    pp_size=1,
    torch_compile=False,
    trains_on_generated_rollouts=False,
    auto_find_batch_size=False,
    row_token_bound=SEQ,
    multimodal_rows=False,
    ep_group_size=1,
    looped_layers=False,
    cuda=True,
    fingerprint=FINGERPRINT,
)


@pytest.mark.parametrize(
    "change",
    [
        {"cuda": False},
        {"gradient_checkpointing": False},
        {"num_layers": 0},
        {"every_n_layers_configured": True},
        {"offload": True},
        {"pp_size": 2},
        {"torch_compile": True},
        {"trains_on_generated_rollouts": True},
        {"auto_find_batch_size": True},
        {"row_token_bound": None},
        {"multimodal_rows": True},
        {"looped_layers": True},
    ],
)
def test_each_refusal_fires_alone(change):
    """The refusal names the setting that runs without a plan, since a reason can be a property of the user's run."""
    assert refusal_reasons(_CLEAN) == []
    assert len(refusal_reasons(dataclasses.replace(_CLEAN, **change))) == 1


def _consensus_worker(rank: int, out_dir: str):
    # Routing skew: each rank's hot-rank receive count, hence its readings, differs.
    local = _memory(
        peak=2600 + 150 * rank,
        head_phase_peak=2500 + 150 * rank,
        layer_backward_peaks=tuple(2600 + 150 * rank - 20 * layer for layer in range(LAYERS)),
        optimizer_peak=2000 + 150 * rank,
        layer_recompute_bytes=tuple(60 + 10 * rank + layer for layer in range(LAYERS)),
        layer_recompute_us=tuple(50 + (rank * 7 + layer * 3) % 11 for layer in range(LAYERS)),
        layer_input_bytes=8 - rank % 2,
        reserved_peak=2600 + 150 * rank,
        non_torch_bytes=30 * rank,
        tokens=1000,
    )
    naive = resolve_kept_layers(local, plan_budget_bytes(local, 4800, 8, expandable_segments=False), LAYERS)[0]
    world = step_memory_across_ranks(local, 1000, 1000)
    kept = resolve_kept_layers(world, plan_budget_bytes(world, 4800, 8, expandable_segments=False), LAYERS)[0]
    plan = GradientCheckpointingPlan(kept_layers=tuple(sorted(kept)), fingerprint=FINGERPRINT)
    agree_plan(plan)  # passes: the inputs were world-reduced first
    try:
        agree_plan(dataclasses.replace(plan, kept_layers=()) if rank == 3 else plan)
        diverged = None
    except ValueError as error:
        diverged = str(error)
    with open(os.path.join(out_dir, f"rank{rank}.json"), "w") as f:
        json.dump(
            {"naive": sorted(naive), "world": dataclasses.asdict(world), "plan": sorted(kept), "diverged": diverged},
            f,
        )


def test_world_reduced_readings_give_every_rank_one_plan_and_a_divergence_raises_everywhere(tmp_path):
    run_gloo_ranks(_consensus_worker, WORLD, str(tmp_path))
    results = [json.loads((tmp_path / f"rank{r}.json").read_text()) for r in range(WORLD)]
    assert len({tuple(r["plan"]) for r in results}) == 1
    assert len({tuple(r["naive"]) for r in results}) > 1  # without the reduction the ranks would disagree
    world = results[0]["world"]
    assert world["peak"] == 2600 + 150 * (WORLD - 1)  # the hottest rank governs
    assert world["layer_backward_peaks"] == [2600 + 150 * (WORLD - 1) - 20 * layer for layer in range(LAYERS)]
    assert world["layer_input_bytes"] == 7  # and the smallest checkpoint input
    assert world["reserved_peak"] == 2600 + 150 * (WORLD - 1)
    assert world["layer_recompute_bytes"] == [60 + 10 * (WORLD - 1) + layer for layer in range(LAYERS)]
    # The slowest rank's recompute per layer, which the step waits for.
    assert world["layer_recompute_us"] == [
        max(50 + (rank * 7 + layer * 3) % 11 for rank in range(WORLD)) for layer in range(LAYERS)
    ]
    # The most memory outside any rank's allocator.
    assert world["non_torch_bytes"] == 30 * (WORLD - 1)
    assert 0 < len(results[0]["plan"]) < LAYERS  # relaxed, not either extreme
    # It names the field and the bypass that works.
    assert all(r["diverged"] and "kept_layers" in r["diverged"] for r in results)
    assert all("gradient_checkpointing_plan: off" in r["diverged"] for r in results)


def _ratio_worker(rank: int, out_dir: str):
    # Rank 0 is the hottest; rank 1 allocates less but reserves the most per allocated byte (90 against 120).
    peak = 100 - 10 * rank
    local = _memory(
        peak=peak, head_phase_peak=peak, layer_backward_peaks=(peak,) * LAYERS, reserved_peak=100 + 20 * rank
    )
    world = step_memory_across_ranks(local, local.tokens, local.tokens)
    with open(os.path.join(out_dir, f"rank{rank}.json"), "w") as f:
        json.dump(
            {
                "peak": world.peak,
                "reserved": world.reserved_peak,
                "budget": plan_budget_bytes(world, 1000, 1, expandable_segments=False),
            },
            f,
        )


def test_the_budget_takes_the_reserve_ratio_of_the_most_fragmented_rank(tmp_path):
    """The world view prices the hottest rank's peak at the largest reserved-to-allocated ratio any rank measured,
    since each device holds its own reserve."""
    run_gloo_ranks(_ratio_worker, 2, str(tmp_path))
    results = [json.loads((tmp_path / f"rank{rank}.json").read_text()) for rank in range(2)]
    assert all(r == {"peak": 100, "reserved": 134, "budget": 930 * 100 // 134} for r in results)
    # At this budget the fragmented rank's reserve fits its 930-byte share; at max(peak) / max(reserved) it would not.
    assert (
        results[0]["budget"] * 120 / 90
        <= 930
        < plan_budget_bytes(_memory(reserved_peak=120), 1000, 1, expandable_segments=False) * 120 / 90
    )


def test_an_unfinished_plan_caps_the_next_launch_at_half_its_kept_layers_and_a_finished_one_sets_none():
    assert resolve_kept_cap(None, FINGERPRINT, LAYERS) == LAYERS
    for kept in (tuple(range(LAYERS)), (1, 3, 5), (6,), ()):
        unfinished = GradientCheckpointingPlan(kept_layers=kept, fingerprint=FINGERPRINT)
        assert resolve_kept_cap(unfinished, FINGERPRINT, LAYERS) == len(kept) // 2
        # A finished plan is no OOM evidence, and a record made for other inputs prices another footprint.
        assert resolve_kept_cap(dataclasses.replace(unfinished, finished=True), FINGERPRINT, LAYERS) == LAYERS
        assert resolve_kept_cap(unfinished, {**FINGERPRINT, "max_length": 4096}, LAYERS) == LAYERS
    with pytest.raises(ValueError, match="keeps layers"):
        resolve_kept_cap(
            GradientCheckpointingPlan(kept_layers=(LAYERS,), fingerprint=FINGERPRINT), FINGERPRINT, LAYERS
        )


class _Args:
    def __init__(self, output_dir):
        self.output_dir = output_dir


class _State:
    def __init__(self, global_step: int = 0):
        self.global_step = global_step


def _drive(callback, kind: str, tracker, output_dir: str, steps: int, *, state=None, batch=1, seq=SEQ, finish=True):
    """One launch through the callback's hooks in the Trainer's order, with train end only when the run ``finish``es.
    The model dies with the call because the ledger counts the weights a forward views, and an earlier launch's would
    sit under this one's peaks. ``seq`` may be a list, one row length per step."""
    gc.collect()
    model = _enabled(kind)
    optimizer = _optimizer(model)
    args, state = _Args(output_dir), state or _State()
    callback.on_train_begin(args, state, None, model=model)
    trace = []
    for step in range(steps):
        callback.on_step_begin(args, state, None, model=model)
        before_optimizer = functools.partial(callback.on_pre_optimizer_step, args, state, None)
        length = seq[step] if isinstance(seq, list) else seq
        peak = _train_step(
            model, optimizer, tracker, before_optimizer, seed=state.global_step, batch=batch, seq=length
        )
        state.global_step += 1
        callback.on_step_end(args, state, None, model=model)
        trace.append((peak, callback.plan.kept_layers if callback.plan else None))
    if finish:
        callback.on_train_end(args, state, None)
    return trace, [m.gradient_checkpointing for m in model.modules() if isinstance(m, GradientCheckpointingLayer)]


def _launch(tracker, output_dir: str, *, finish: bool, total_device_bytes: int = 2**40, steps: int = 3) -> int:
    callback = GradientCheckpointingPlanCallback(
        _CLEAN,
        total_device_bytes=total_device_bytes,
        max_kept=restore_kept_cap(output_dir, FINGERPRINT, LAYERS),
        reader=_reader(tracker),
    )
    _, flags = _drive(callback, "dense", tracker, output_dir, steps, finish=finish)
    kept = callback.plan.kept_layers
    assert flags == [i not in kept for i in range(LAYERS)]  # it reached the layers
    return len(kept)


def test_restarts_after_unfinished_runs_halve_to_full_and_a_finished_run_lifts_the_cap(tmp_path):
    """The OOM-loop guard: each launch after an unfinished plan keeps at most half as many layers, down to none."""
    tracker, out = _LiveBytes(), str(tmp_path)
    plans = [_launch(tracker, out, finish=False) for _ in range(6)]  # roomy: each measures all, then it crashes
    assert plans == [LAYERS, 4, 2, 1, 0, 0]
    assert _launch(tracker, out, finish=True) == 0
    assert json.loads((tmp_path / RUN_PLAN_FILE).read_text())["finished"]
    assert _launch(tracker, out, finish=False) == LAYERS
    # Negative control: without the record every launch replays the plan that crashed.
    replays = []
    for _ in range(3):
        os.remove(tmp_path / RUN_PLAN_FILE)
        replays.append(_launch(tracker, out, finish=False))
    assert replays == [LAYERS] * 3


def test_a_cap_never_relaxes_the_plan_the_launch_measures(tmp_path):
    """A relaunch whose own step fits fewer layers than the cap keeps what its budget fits, and the cap still halves
    a smaller unfinished plan. The fingerprint does not hold the optimizer, adapters or kernels."""
    reading = _measured("dense", _LiveBytes())[2]
    order = keep_order(reading)
    # Between the three- and four-layer predictions, so three layers are what this launch's step fits.
    target = (predict_peak(reading, frozenset(order[:3])) + predict_peak(reading, frozenset(order[:4]))) // 2
    tight = int(target / DENSE_BUDGET_FRACTION)
    tracker, out = _LiveBytes(), str(tmp_path)
    save_gradient_checkpointing_plan(out, GradientCheckpointingPlan(kept_layers=tuple(ALL), fingerprint=FINGERPRINT))
    assert _launch(tracker, out, finish=False, total_device_bytes=tight) == 3  # not the cap's four
    assert _launch(tracker, out, finish=False, total_device_bytes=tight) == 1  # three did not finish
    # The same budget with no record keeps three.
    os.remove(tmp_path / RUN_PLAN_FILE)
    assert _launch(tracker, out, finish=False, total_device_bytes=tight) == 3


def _record_worker(rank: int, out_dir: str):
    outcome = {}
    writers = []
    staged_file = plan_callback.staged_file

    def counting_staged_file(*args, **kwargs):
        writers.append(args[1])
        return staged_file(*args, **kwargs)

    shared = os.path.join(out_dir, "shared")
    unfinished = GradientCheckpointingPlan(kept_layers=tuple(ALL), fingerprint=FINGERPRINT)
    with mock.patch.object(plan_callback, "staged_file", counting_staged_file):
        save_gradient_checkpointing_plan(shared, unfinished)
    outcome["writes"] = len(writers)
    outcome["cap"] = restore_kept_cap(shared, FINGERPRINT, LAYERS)
    save_gradient_checkpointing_plan(shared, dataclasses.replace(unfinished, finished=True))
    outcome["finished"] = restore_kept_cap(shared, FINGERPRINT, LAYERS)
    save_gradient_checkpointing_plan(shared, unfinished)
    outcome["other_inputs"] = restore_kept_cap(shared, {**FINGERPRINT, "max_length": 4096}, LAYERS)
    outcome["absent"] = restore_kept_cap(os.path.join(out_dir, "empty"), FINGERPRINT, LAYERS)
    # A record another version wrote sets no cap, and is not refused.
    other_version = os.path.join(out_dir, "other_version")
    if rank == 0:
        os.makedirs(other_version)
        with open(os.path.join(other_version, RUN_PLAN_FILE), "w") as f:
            json.dump({"every_n_layers": 4, "fingerprint": FINGERPRINT, "finished": False, "version": 1}, f)
    torch.distributed.barrier()
    outcome["other_version"] = restore_kept_cap(other_version, FINGERPRINT, LAYERS)
    # A per-node output filesystem where only node 0 kept an unfinished record: every rank takes its cap.
    node = os.path.join(out_dir, f"node{rank}")
    os.makedirs(node, exist_ok=True)
    if rank == 0:
        with open(os.path.join(node, RUN_PLAN_FILE), "w") as f:
            json.dump(
                dataclasses.asdict(GradientCheckpointingPlan(kept_layers=(1, 3, 5, 7), fingerprint=FINGERPRINT)), f
            )
    outcome["torn"] = restore_kept_cap(node, FINGERPRINT, LAYERS)
    # A copy unreadable on one node raises on every rank instead of stranding the others in the reduce.
    if rank == 2:
        with open(os.path.join(node, RUN_PLAN_FILE), "w") as f:
            f.write("{not json")
    try:
        restore_kept_cap(node, FINGERPRINT, LAYERS)
        outcome["unreadable"] = None
    except ValueError as error:
        outcome["unreadable"] = str(error)
    with open(os.path.join(out_dir, f"rank{rank}.json"), "w") as f:
        json.dump(outcome, f)


def test_record_is_written_by_the_save_rank_read_on_every_rank_and_torn_copies_resolve_or_raise_everywhere(tmp_path):
    run_gloo_ranks(_record_worker, WORLD, str(tmp_path))
    assert sorted(os.listdir(tmp_path / "shared")) == [RUN_PLAN_FILE]  # no stage left
    for rank in range(WORLD):
        outcome = json.loads((tmp_path / f"rank{rank}.json").read_text())
        # The shared filesystem's one save rank writes; every other rank only joins the barrier.
        assert outcome["writes"] == (1 if rank == 0 else 0), rank
        assert outcome["cap"] == LAYERS // 2 and outcome["finished"] == LAYERS
        assert outcome["other_inputs"] == LAYERS and outcome["absent"] == LAYERS
        assert outcome["other_version"] == LAYERS
        assert outcome["torn"] == 2  # node 0's four kept layers, halved
        assert outcome["unreadable"] and "failed on 1 of 4 rank(s) [2]" in outcome["unreadable"]


class _PlainTrainer:
    SYNCS_TO_EXTERNAL_GENERATOR = False
    POLICY_GRADIENT_LOSS = False


class _RolloutTrainer:
    SYNCS_TO_EXTERNAL_GENERATOR = True
    POLICY_GRADIENT_LOSS = True


def test_run_context_refuses_what_the_config_and_trainer_rule_out(tmp_path):
    model = _enabled("moe")
    sft = functools.partial(
        SFTConfig, output_dir=str(tmp_path), bf16=False, use_cpu=True, gradient_checkpointing=True, max_length=SEQ
    )
    build = functools.partial(
        build_plan_context,
        model=model,
        parallelism_config=ParallelismConfig(),
        trainer_cls=_PlainTrainer,
        row_token_bound=SEQ,
        multimodal_rows=False,
    )
    configs = {
        "explicit": sft(gradient_checkpointing_kwargs={"every_n_layers": 2}),
        "offload": sft(gradient_checkpointing_kwargs={"offload": True}),
        "is off": sft(gradient_checkpointing=False),
        "torch_compile": sft(torch_compile=True),
        "auto_find_batch_size": sft(auto_find_batch_size=True),
    }
    plain = sft()
    looped = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    with mock.patch.object(torch.cuda, "is_available", return_value=True):
        clean = build(plain)
        refused = {
            **{word: build(config) for word, config in configs.items()},
            "no bound": build(plain, row_token_bound=None),
            "generation": build(plain, trainer_cls=_RolloutTrainer),
            "multimodal": build(plain, multimodal_rows=True),
            "pipeline": build(plain, parallelism_config=ParallelismConfig(pp_size=2, world_size=4, gpus_per_node=2)),
            "loops": build(plain, model=looped),
        }
    assert refusal_reasons(clean) == [] and clean.num_layers == LAYERS
    fingerprint = build_plan_fingerprint(
        plain, model, ParallelismConfig(), num_layers=clean.num_layers, total_device_bytes=2**30
    )
    assert fingerprint["max_length"] == SEQ and fingerprint["num_layers"] == LAYERS
    assert fingerprint["model_type"] == "qwen3_moe" and fingerprint["total_device_bytes"] == 2**30
    for word, context in refused.items():
        reasons = refusal_reasons(context)
        assert len(reasons) == 1 and word in reasons[0], (word, reasons)
    with mock.patch.object(torch.cuda, "is_available", return_value=False):
        assert any("no GPU" in reason for reason in refusal_reasons(build(plain)))


def _callback_worker(rank: int, out_dir: str, budget_case: str):
    torch.set_num_threads(2)
    batch = 1 + rank  # rank 1 runs twice the rows, the hot rank of the world
    bound = 2 * SEQ
    # The world reading the callback's own second step takes: the same model, rows and seeds.
    local = _measured("moe", _LiveBytes(), batch=batch)[2]
    world = step_memory_across_ranks(local, local.tokens, bound)
    order = keep_order(world)
    if budget_case == "roomy":
        total_device_bytes = 2**40
    else:
        # Between the world's four- and five-layer predictions, so four layers are the one answer that fits.
        target = (predict_peak(world, frozenset(order[:4])) + predict_peak(world, frozenset(order[:5]))) // 2
        total_device_bytes = int(target / DENSE_BUDGET_FRACTION)
    context = dataclasses.replace(_CLEAN, row_token_bound=bound)
    tracker = _LiveBytes()

    def callback(max_kept=None):
        return GradientCheckpointingPlanCallback(
            context, total_device_bytes=total_device_bytes, max_kept=max_kept, reader=_reader(tracker)
        )

    measured = callback()
    trace, _ = _drive(measured, "moe", tracker, out_dir, 4, batch=batch)
    restarted = callback(restore_kept_cap(out_dir, FINGERPRINT, LAYERS))
    restarted_trace, _ = _drive(restarted, "moe", tracker, out_dir, 3, batch=batch)
    # A launch with no record measures at its own second step, wherever global_step stands.
    late_trace, _ = _drive(
        callback(), "moe", tracker, os.path.join(out_dir, "late"), 2, state=_State(100), batch=batch
    )
    # Rank 0's rows grow to the bound after the measured step: the plan priced them.
    grown_trace, _ = _drive(
        callback(), "moe", tracker, os.path.join(out_dir, "grown"), 4, batch=1, seq=[SEQ, SEQ, 2 * SEQ, 2 * SEQ]
    )
    kept = measured.plan.kept_layers
    with open(os.path.join(out_dir, f"rank{rank}.json"), "w") as f:
        json.dump(
            {
                "plan": list(kept),
                "restarted": list(restarted.plan.kept_layers),
                "restarted_cap": restarted.max_kept,
                "late": [plan is not None for _peak, plan in late_trace],
                "predicted": predict_peak(world, frozenset(kept)),
                "budget": plan_budget_bytes(world, total_device_bytes, 1, expandable_segments=False),
                "peaks": [peak for peak, _plan in trace],
                "restarted_peaks": [peak for peak, _plan in restarted_trace],
                "grown_peaks": [peak for peak, _plan in grown_trace],
            },
            f,
        )


@pytest.mark.parametrize("budget_case", ["roomy", "tight"])
def test_callback_measures_step_two_keeps_one_set_on_every_rank_and_a_relaunch_after_it_finished_measures_the_same(
    tmp_path, budget_case
):
    run_gloo_ranks(_callback_worker, 2, str(tmp_path), budget_case)
    results = [json.loads((tmp_path / f"rank{r}.json").read_text()) for r in range(2)]
    print(json.dumps({"case": budget_case, "ranks": results}))
    plan = results[0]["plan"]
    assert len(plan) == (LAYERS if budget_case == "roomy" else 4)
    assert all(r["plan"] == plan and r["restarted"] == plan and r["restarted_cap"] == LAYERS for r in results)
    assert all(r["late"] == [False, True] for r in results)
    hot = results[1]
    # Steps 1-2 fully checkpointed, steps 3-4 at the plan. The hot rank stays under the world prediction.
    assert hot["peaks"][1] < hot["peaks"][2] <= hot["predicted"] <= hot["budget"]
    # The hot rank's rows are the bound, so the world view over-reads it only by the min-reduced checkpoint input.
    assert hot["peaks"][2] >= 0.97 * hot["predicted"]
    # The relaunch runs its first two steps fully checkpointed again, then the same plan.
    assert all(r["restarted_peaks"] == r["peaks"][:3] for r in results)
    # Rows that reach the bound only after the measured step stay under the prediction.
    assert results[0]["grown_peaks"][2] <= results[0]["predicted"]


def test_the_callback_keeps_every_layer_on_short_rows_whose_peak_is_the_optimizer_step(tmp_path):
    """A budget just above the all-kept prediction keeps every layer, and the step stays under it."""
    seq = SEQ // 4
    reading = _measured("dense", _LiveBytes(), seq=seq)[2]
    predicted = predict_peak(reading, ALL)
    tracker = _LiveBytes()
    callback = GradientCheckpointingPlanCallback(
        dataclasses.replace(_CLEAN, row_token_bound=seq),
        total_device_bytes=int(predicted * 1.01 / DENSE_BUDGET_FRACTION),
        reader=_reader(tracker),
    )
    trace, _ = _drive(callback, "dense", tracker, str(tmp_path), 3, seq=seq)
    assert callback.plan.kept_layers == tuple(ALL) and trace[2][0] <= predicted


def _trained(kind: str, steps: int, seq: int, callback=None, output_dir: str = "") -> dict[str, torch.Tensor]:
    """The weights after ``steps`` optimizer steps, through ``callback``'s hooks when given, fully checkpointed else."""
    gc.collect()
    model, tracker = _enabled(kind), _LiveBytes()
    if callback is not None:
        callback.reader = _reader(tracker)
    optimizer = _optimizer(model)
    args, state = _Args(output_dir), _State()
    for _ in range(steps):
        before_optimizer = None
        if callback is not None:
            callback.on_step_begin(args, state, None, model=model)
            before_optimizer = functools.partial(callback.on_pre_optimizer_step, args, state, None)
        _train_step(model, optimizer, tracker, before_optimizer, seed=state.global_step, seq=seq)
        state.global_step += 1
        if callback is not None:
            callback.on_step_end(args, state, None, model=model)
    if callback is not None:
        callback.on_train_end(args, state, None)
    return {name: parameter.detach().clone() for name, parameter in model.named_parameters()}


@pytest.mark.parametrize("budget_case", ["roomy", "tight"])
def test_nemotron_h_under_the_plan_trains_bitwise_and_a_budget_under_full_checkpointing_keeps_nothing(
    tmp_path, budget_case
):
    """With no dropout a kept layer holds the values its recompute would rebuild, so steps 3 and 4 at the plan end on
    the fully checkpointed run's weights bit for bit. A budget below the fully checkpointed peak keeps no layer."""
    seq, steps = 64, 4
    reading = _measured("nemotron_h", _LiveBytes(), seq=seq)[2]
    layers = len(reading.layer_recompute_bytes)
    if budget_case == "roomy":
        total_device_bytes = 2**40
    else:
        total_device_bytes = int(0.9 * predict_peak(reading, frozenset()) / DENSE_BUDGET_FRACTION)
    callback = GradientCheckpointingPlanCallback(
        dataclasses.replace(_CLEAN, num_layers=layers, row_token_bound=seq), total_device_bytes=total_device_bytes
    )
    planned = _trained("nemotron_h", steps, seq, callback, str(tmp_path))
    assert callback.plan.kept_layers == (tuple(range(layers)) if budget_case == "roomy" else ())
    reference = _trained("nemotron_h", steps, seq)
    assert planned.keys() == reference.keys()
    assert all(torch.equal(planned[name], reference[name]) for name in reference)


def test_a_measured_step_past_the_rows_bound_keeps_every_layer_checkpointed(tmp_path, caplog):
    tracker = _LiveBytes()
    callback = GradientCheckpointingPlanCallback(
        dataclasses.replace(_CLEAN, row_token_bound=SEQ // 2), total_device_bytes=2**40, reader=_reader(tracker)
    )
    with caplog.at_level(logging.WARNING, logger=plan_callback.__name__):
        trace, flags = _drive(callback, "dense", tracker, str(tmp_path), 3)
    assert callback.plan.kept_layers == () and all(flags)
    assert "past the 256 its rows allow" in caplog.text


def test_the_plan_line_names_the_margin_of_a_run_priced_far_above_its_measured_step_and_only_then(tmp_path, caplog):
    lines = {}
    for ratio in (1, 8):
        tracker = _LiveBytes()
        context = dataclasses.replace(_CLEAN, row_token_bound=ratio * SEQ)
        callback = GradientCheckpointingPlanCallback(context, total_device_bytes=2**40, reader=_reader(tracker))
        caplog.clear()
        with caplog.at_level(logging.INFO, logger=plan_callback.__name__):
            _drive(callback, "dense", tracker, str(tmp_path / str(ratio)), 3)
        (lines[ratio],) = [r.message for r in caplog.records if r.message.startswith("Checkpointing plan at")]
    assert "cut by" not in lines[1]
    assert (
        "against a" in lines[8] and "GiB budget, cut by 10.0% for pricing 8.0x the measured tokens (fully" in lines[8]
    )


def test_the_plan_logs_every_layers_recompute_microseconds_and_bytes_once(tmp_path, caplog):
    tracker = _LiveBytes()
    callback = GradientCheckpointingPlanCallback(_CLEAN, total_device_bytes=2**40, reader=_reader(tracker))
    with caplog.at_level(logging.INFO, logger=plan_callback.__name__):
        _drive(callback, "dense", tracker, str(tmp_path), 3)
    (line,) = [record.message for record in caplog.records if record.message.startswith("Plan ledger")]
    ledger = ast.literal_eval(line.split(": ", 1)[1])
    assert len(ledger) == LAYERS and all(us >= 0 and mib > 0 for us, mib in ledger)


@pytest.mark.parametrize(
    ("setting", "state"), [("expandable_segments:True", "on"), ("expandable_segments:False", "off")]
)
def test_the_plan_line_names_its_budget_fraction_and_allocator_state(tmp_path, caplog, monkeypatch, setting, state):
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", setting)
    tracker = _LiveBytes()
    callback = GradientCheckpointingPlanCallback(_CLEAN, total_device_bytes=2**40, reader=_reader(tracker))
    with caplog.at_level(logging.INFO, logger=plan_callback.__name__):
        _drive(callback, "dense", tracker, str(tmp_path), 3)
    (line,) = [record.message for record in caplog.records if record.message.startswith("Checkpointing plan at")]
    assert line.endswith(f"budget fraction {DENSE_BUDGET_FRACTION} with expandable segments {state}).")


def test_the_token_bound_guard_checkpoints_every_layer_of_a_micro_batch_past_the_bound_and_never_raises(caplog):
    model = _enabled("dense")
    kept = frozenset({0, 2})
    apply_checkpointing_policy(model, kept)
    handle = install_token_bound_guard(model, SEQ, kept)
    layers = plan_layers(model)
    ids = torch.randint(0, VOCAB, (1, SEQ + 1))

    def kept_now():
        return frozenset(i for i, layer in enumerate(layers) if not layer.gradient_checkpointing)

    with torch.no_grad():
        model(input_ids=ids)  # an eval forward holds no activations and decides nothing
    assert kept_now() == kept
    model(input_ids=ids[:, :SEQ], labels=ids[:, :SEQ])
    assert kept_now() == kept
    with caplog.at_level(logging.WARNING, logger=plan_callback.__name__):
        loss = model(input_ids=ids, labels=ids).loss
    loss.backward()
    assert kept_now() == frozenset(), "the micro-batch past the bound runs every layer checkpointed"
    (line,) = [record.message for record in caplog.records if "past the" in record.message]
    assert f"{SEQ + 1} tokens, past the {SEQ}" in line and "every layer checkpointed on every rank" in line
    model(input_ids=ids[:, :SEQ], labels=ids[:, :SEQ])
    assert kept_now() == kept, "the next micro-batch within the bound has the plan's layers again"
    handle.remove()
    model(input_ids=ids, labels=ids)
    assert kept_now() == kept


def test_cuda_non_torch_bytes_are_the_device_bytes_the_allocator_does_not_reserve():
    gib = 2**30
    with (
        mock.patch.object(torch.cuda, "mem_get_info", return_value=(30 * gib, 100 * gib)),
        mock.patch.object(torch.cuda, "memory_reserved", return_value=50 * gib),
    ):
        assert plan_callback.CUDA_MEMORY.non_torch() == 20 * gib


def _builder_worker(rank: int, out_dir: str, case: str):
    torch.set_num_threads(1)
    model = _enabled("dense")
    config = SFTConfig(output_dir=out_dir, bf16=False, use_cpu=True, gradient_checkpointing=True, max_length=SEQ)
    # One GPU model reporting two totals (ECC mode), or two GPU models.
    total = 2**34 - (2**30 if case == "mixed_memory" and rank == 1 else 0)
    gpu_model = "H100" if case == "mixed_model" and rank == 1 else "B300"
    build = functools.partial(
        build_gradient_checkpointing_plan_callback,
        config,
        model,
        ParallelismConfig(),
        _PlainTrainer,
        row_token_bound=None if case == "unbounded" else SEQ,
        multimodal_rows=False,
    )
    outcome = {}
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(torch.cuda, "current_device", return_value=0),
        mock.patch.object(torch.cuda, "get_device_properties", return_value=SimpleNamespace(total_memory=total)),
        mock.patch.object(plan_callback, "detect_gpu_model", return_value=gpu_model),
        # A refused run returns before any collective.
        mock.patch.object(plan_callback, "rank_min", side_effect=plan_callback.rank_min) as reduced,
    ):
        try:
            fresh = build()
        except ValueError as error:
            outcome["error"] = str(error)
        else:
            if fresh is None:
                outcome["refused"] = reduced.call_count
            else:
                outcome["cap"] = fresh.max_kept
                outcome["layers"] = fresh.context.num_layers
                outcome["total_device_bytes"] = [
                    fresh.total_device_bytes,
                    fresh.context.fingerprint["total_device_bytes"],
                ]
                save_gradient_checkpointing_plan(
                    out_dir, GradientCheckpointingPlan(kept_layers=(0, 2, 4), fingerprint=fresh.context.fingerprint)
                )
                outcome["after_unfinished"] = build().max_kept
                save_gradient_checkpointing_plan(
                    out_dir,
                    GradientCheckpointingPlan(
                        kept_layers=(0, 2, 4), fingerprint=fresh.context.fingerprint, finished=True
                    ),
                )
                outcome["after_finished"] = build().max_kept
    with open(os.path.join(out_dir, f"rank{rank}.json"), "w") as f:
        json.dump(outcome, f)


@pytest.mark.parametrize("case", ["agreed", "mixed_memory", "mixed_model", "unbounded"])
def test_the_builder_agrees_one_plan_input_across_ranks_and_caps_on_an_unfinished_record(tmp_path, case):
    run_gloo_ranks(_builder_worker, 2, str(tmp_path), case)
    results = [json.loads((tmp_path / f"rank{rank}.json").read_text()) for rank in range(2)]
    if case in ("agreed", "mixed_memory"):
        # Every rank budgets on the smallest device, so one plan fits them all.
        smallest = 2**34 - (2**30 if case == "mixed_memory" else 0)
        for outcome in results:
            assert outcome["cap"] == LAYERS and outcome["layers"] == LAYERS
            assert outcome["total_device_bytes"] == [smallest, smallest]
            assert outcome["after_unfinished"] == 1
            assert outcome["after_finished"] == LAYERS
    elif case == "mixed_model":
        # Every rank raises, naming the field, instead of resolving a plan for a cluster it does not describe.
        assert all("plan's inputs differs across ranks" in r["error"] and "gpu_model" in r["error"] for r in results)
    else:
        assert all(r == {"refused": 0} for r in results)


def test_a_refused_run_keeps_its_checkpointing_and_says_why(tmp_path, caplog):
    config = SFTConfig(output_dir=str(tmp_path), bf16=False, use_cpu=True, gradient_checkpointing=True)
    model = _enabled("dense")
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=False),
        caplog.at_level(logging.INFO, logger=plan_callback.__name__),
    ):
        assert (
            build_gradient_checkpointing_plan_callback(
                config, model, ParallelismConfig(), _PlainTrainer, row_token_bound=SEQ, multimodal_rows=False
            )
            is None
        )
    assert "stays as configured" in caplog.text and "no GPU" in caplog.text
    assert all(m.gradient_checkpointing for m in plan_layers(model))


def test_the_script_hands_the_plan_the_rows_its_caller_names():
    context = ScriptContext(
        parallelism_config=ParallelismConfig(),
        local_rank=0,
        resume_checkpoint=None,
        model_source="model",
        trainer_cls=_PlainTrainer,
    )
    with (
        mock.patch.object(script_entry, "configure_moe_balancing", return_value="none"),
        mock.patch.object(script_entry, "build_run_callbacks", side_effect=lambda *_args, **_kwargs: []),
        mock.patch.object(script_entry, "build_gradient_checkpointing_plan_callback", return_value="plan") as build,
    ):
        args = SimpleNamespace(
            gradient_checkpointing_plan="auto", fused_loss_head_chunk_floor=True, step_walk_memo=True
        )
        assert configure_balancing_and_build_callbacks(
            args, "config", "model", context, row_token_bound=SEQ, multimodal_rows=True
        ) == ["plan"]
        assert build.call_args.kwargs == {"row_token_bound": SEQ, "multimodal_rows": True}
        # A script that names no rows (every trainer but SFT) hands the plan no bound, which it refuses.
        configure_balancing_and_build_callbacks(args, "config", "model", context)
        assert build.call_args.kwargs == {"row_token_bound": None, "multimodal_rows": False}
        build.return_value = None
        assert configure_balancing_and_build_callbacks(args, "config", "model", context) == []
        args.gradient_checkpointing_plan = "off"
        assert configure_balancing_and_build_callbacks(args, "config", "model", context) == []
        assert build.call_count == 3


class _Stop(Exception):
    """Raised by the stubbed callback builder, so ``main()`` runs only as far as it."""


_TURNS = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]


def _sft_main_rows(tmp_path, yaml_body: str, *, preprocessed_packed: bool | None = None, vlm: bool = False) -> dict:
    """The rows ``sft.py:main()`` hands the callback builder; ``preprocessed_packed=None`` keeps the dataset raw."""
    module = load_script_module("scripts/training/sft.py", "halo_test_sft_checkpointing_plan")
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        f"model_name_or_path: stub/model\ndataset:\n- dummy/dataset\noutput_dir: {tmp_path / 'out'}\n"
        f"bf16: false\nuse_cpu: true\nmax_length: {SEQ}\ngradient_checkpointing_plan: auto\n{yaml_body}"
    )
    rows = {"prompt": [_TURNS]}
    dataset = DatasetDict({"train": Dataset.from_dict(rows), "test": Dataset.from_dict(rows)})
    runtime = SimpleNamespace(
        parallelism_config=ParallelismConfig(),
        model_source="stub/model",
        local_rank=0,
        resume_checkpoint=None,
        trainer_cls=_PlainTrainer,
    )
    policy = SimpleNamespace(model=mock.Mock(), tokenizer=mock.Mock(), processing_class=mock.Mock())
    captured = {}

    def build_callbacks(*_args, **kwargs):
        captured.update(row_token_bound=kwargs["row_token_bound"], multimodal_rows=kwargs["multimodal_rows"])
        raise _Stop

    no_op = {
        name: mock.DEFAULT
        for name in (
            "reject_multi_document_rows",
            "reject_unsupported_vlm_sft_options",
            "install_resolved_tokenizer",
            "apply_text_path_padding_side",
            "apply_vision_options",
            "log_model_info",
            "log_script_dataset_examples",
        )
    }
    data = (dataset["train"], dataset["test"], None, mock.Mock())
    with (
        mock.patch.multiple(module, **no_op),
        mock.patch.object(module, "probe_checkpoint", return_value=(Qwen3Config(), vlm)),
        mock.patch.object(module, "has_dense_kernel_row_refusal", return_value=False),
        mock.patch.object(module, "init_training_script", return_value=runtime),
        mock.patch.object(
            module, "load_script_datasets", return_value=((dataset, preprocessed_packed is not None), False)
        ),
        mock.patch.object(module, "resolve_vlm_run", return_value=vlm),
        mock.patch.object(
            module, "load_preprocessed_metadata", return_value=SimpleNamespace(packed=preprocessed_packed, is_vlm=vlm)
        ),
        mock.patch.object(module, "plan_row_attention", return_value=SimpleNamespace(attn_default=None)),
        mock.patch.object(module, "load_policy_model", return_value=policy),
        mock.patch.object(module, "apply_max_length", return_value=policy.tokenizer),
        mock.patch.object(module, "configure_adapter_training", return_value=None),
        mock.patch.object(module, "_prepare_text_data", return_value=data),
        mock.patch.object(module, "_prepare_vlm_data", return_value=data),
        mock.patch.object(module.GenerateExamplesCallback, "from_config", return_value=None),
        mock.patch.object(module, "configure_balancing_and_build_callbacks", side_effect=build_callbacks),
        mock.patch("halo.entrypoints.script.install_log_tee"),
        mock.patch.object(sys, "argv", ["prog", str(config_file)]),
        pytest.raises(_Stop),
    ):
        module.main()
    return captured


@pytest.mark.parametrize(
    ("yaml_body", "preprocessed_packed", "vlm", "row_token_bound"),
    [
        ("packing: true\n", None, False, 8 * SEQ),
        ("", None, False, 8 * SEQ),
        ("per_device_train_batch_size: 2\n", None, False, 2 * SEQ),
        # A row pads up to the collator's multiple.
        ("pad_to_multiple_of: 100\n", None, False, 8 * 600),
        ("", True, False, 8 * SEQ),
        ("packing: true\n", False, False, 8 * SEQ),
        ("packing: true\n", None, True, 8 * SEQ),
    ],
    ids=["raw_packed", "raw_unpacked", "batch_2", "padded", "preprocessed_packed", "preprocessed_unpacked", "vlm"],
)
def test_sft_hands_the_plan_the_rows_bound_its_collator_keeps(
    tmp_path, yaml_body, preprocessed_packed, vlm, row_token_bound
):
    captured = _sft_main_rows(tmp_path, yaml_body, preprocessed_packed=preprocessed_packed, vlm=vlm)
    assert captured == {"row_token_bound": row_token_bound, "multimodal_rows": vlm}


def test_context_parallelism_splits_a_rows_bound_over_its_ranks():
    module = load_script_module("scripts/training/sft.py", "halo_test_sft_checkpointing_plan")
    sft_config = SimpleNamespace(max_length=1001, per_device_train_batch_size=2, pad_to_multiple_of=None)
    cp = SimpleNamespace(is_cp_mode=True, cp_size=4)
    # Padded to the CP multiple, 1,004, then a quarter of the two rows on each rank.
    assert module._row_token_bound(sft_config, cp) == 2 * 1004 // 4
    assert module._row_token_bound(sft_config, SimpleNamespace(is_cp_mode=False, cp_size=1)) == 2 * 1001


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
