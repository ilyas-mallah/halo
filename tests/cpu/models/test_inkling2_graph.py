"""The backbone CUDA graph's gate, its one entry, and the hand-over of the kit's own trainer call to it, with the CUDA
calls (capture, sync debug mode, the allocator) and the device test replaced by CPU stand-ins. What a device runs is
the GPU test's."""

from __future__ import annotations

from types import MethodType, SimpleNamespace

import pytest
import torch

import halo.model_loading.liger.cross_entropy as fused_head
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX, register_inkling2_relative_flex
from halo.models.families import inkling2_graph as graph
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.gradient_checkpointing_plan import apply_call_policy
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.tiny_models import TINY_MOE_VLM_FAMILIES, tiny_family_model
from tests.cpu.callbacks.test_gradient_checkpointing_call_plan import CALLS, _looped_model
from tests.cpu.models.test_inkling2_relative_flex import kernel_on_cpu

TOKENS = (1, 48)
# What Mini's trainer hands the backbone beside its embeddings (TRL's loss flags).
TRAINER_KWARGS = {"return_token_accuracy": True, "use_token_scaling": False}


@pytest.fixture(autouse=True)
def patched_family():
    apply_inkling2_patches()
    register_inkling2_relative_flex()


@pytest.fixture
def cuda(monkeypatch):
    """CPU stand-ins for the CUDA calls the graph makes, and the events they saw."""
    events, modes = [], ["default"]

    def make_graphed_callables(module, sample_args, **kwargs):
        events.append(("capture", tuple(sample_args[0].shape), kwargs["num_warmup_iters"]))
        weight = next(parameter for parameter in module.parameters() if parameter.requires_grad)
        module.forward = lambda tensor: events.append(("replay",)) or (weight.sum() * tensor.float()).unsqueeze(-1)
        return module

    monkeypatch.setattr(graph, "_hopper", lambda _: True)
    monkeypatch.setattr(torch.cuda, "make_graphed_callables", make_graphed_callables)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_: events.append(("synchronize",)))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append(("empty_cache",)))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *_: 0)
    monkeypatch.setattr(torch.cuda, "get_sync_debug_mode", lambda: modes[-1])
    monkeypatch.setattr(torch.cuda, "set_sync_debug_mode", lambda mode: modes.append(mode) or events.append((mode,)))
    return events


def _backbone_with(unchecked: int = CALLS):
    text = _looped_model().model
    apply_call_policy(text, unchecked, CALLS)
    return text


def _embeds(shape=TOKENS, requires_grad=True):
    return torch.zeros((*shape, 8), requires_grad=requires_grad)


def _call_of(text):
    weight = next(parameter for parameter in text.parameters() if parameter.requires_grad)
    runs = []

    def call(tensor):
        runs.append(tuple(tensor.shape))
        return (weight.sum() * tensor.float()).unsqueeze(-1)

    return call, runs


def _wait_a_gradient(text):
    parameter = next(parameter for parameter in text.parameters() if parameter.requires_grad)
    parameter.grad = torch.zeros_like(parameter)


def _captures(events):
    return [event for event in events if event[0] == "capture"]


def test_the_gate_takes_embeddings_with_the_trainers_flags_and_refuses_off_a_device():
    text = _backbone_with()
    assert graph.refusal(text, _embeds(), TRAINER_KWARGS) == "not an SM90 device"


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda text: apply_call_policy(text, CALLS - 1, CALLS), "a layer call is checkpointed"),
        (lambda text: apply_call_policy(text, 0, CALLS), "a layer call is checkpointed"),
        (_wait_a_gradient, "a gradient is waiting"),
        (lambda text: text.layers[0].register_forward_hook(lambda *_: None), "a hook is registered"),
        (lambda text: setattr(text.layers[1], "balancing_biases", torch.zeros(2)), "a balancing bias is on"),
    ],
    ids=["one_checked", "all_checked", "grad_waiting", "hook", "balancing"],
)
def test_the_gate_refuses_what_a_replay_would_get_wrong(cuda, change, reason):
    text = _backbone_with()
    assert graph.refusal(text, _embeds(), TRAINER_KWARGS) is None
    change(text)
    assert reason in graph.refusal(text, _embeds(), TRAINER_KWARGS)


def test_the_gate_names_every_reason_and_each_argument_it_refuses(cuda, monkeypatch):
    text = _backbone_with()
    text.layers[0].register_forward_hook(lambda *_: None)
    monkeypatch.setenv("HALO_INKLING2_BACKBONE_GRAPH", "0")
    refused = graph.refusal(text, _embeds((1, graph.MAX_GRAPH_TOKENS + 1)), {"output_router_logits": True})
    for part in ("is off", "tokens", "beyond the input ids or embeddings: output_router_logits", "hook"):
        assert part in refused
    monkeypatch.delenv("HALO_INKLING2_BACKBONE_GRAPH")
    text = _backbone_with()
    assert "cache_position" in graph.refusal(text, _embeds(), {"cache_position": torch.arange(48)})
    assert "output_hidden_states" in graph.refusal(text, _embeds(), {"output_hidden_states": True})
    assert graph.refusal(text, _embeds(), {"output_hidden_states": False, "labels": None, **TRAINER_KWARGS}) is None
    assert graph.refusal(text, _embeds((2, graph.MAX_GRAPH_TOKENS // 2)), {}) is None


def test_the_counter_reset_and_the_input_gradient_hook_are_not_hooks_a_replay_would_lose():
    text = _backbone_with()
    assert text._call_tail_hook is not None and any(module._forward_hooks for module in text.modules())
    assert not graph._has_hooks(text)


def test_the_first_training_row_is_dry_run_then_captured_and_the_next_replays(cuda):
    text, entry = _backbone_with(), graph.BackboneGraph()
    call, runs = _call_of(text)
    for _ in range(2):
        assert entry.run(text, call, _embeds(), TRAINER_KWARGS) is not None
    # The dry run (a first pass, a second with sync errors on, then the mode back), one capture of one warm-up, the
    # two eager passes and the replay of the bit check, and replays that run no call.
    assert [event for event in cuda if event[0] in ("error", "default", "capture")] == [
        ("error",),
        ("default",),
        ("capture", (*TOKENS, 8), 1),
    ]
    assert runs == [(*TOKENS, 8)] * 4
    assert [event for event in cuda if event[0] == "replay"] == [("replay",)] * 3
    assert entry.off is None


def test_a_checkpointed_call_waits_for_the_plan_then_the_refusal_is_final(cuda):
    text, entry = _backbone_with(0), graph.BackboneGraph()
    call, runs = _call_of(text)
    text.eval()
    assert entry.run(text, call, _embeds(), {}) is None and entry.off is None
    text.train()
    for _ in range(graph.PLAN_WAIT_FORWARDS):
        assert entry.run(text, call, _embeds(), {}) is None and entry.off is None
    assert entry.run(text, call, _embeds(), {}) is None and "checkpointed" in entry.off
    apply_call_policy(text, CALLS, CALLS)
    assert entry.run(text, call, _embeds(), {}) is None and not _captures(cuda) and not runs


def test_a_plan_set_after_the_first_forward_takes_the_graph_on_the_next(cuda):
    text, entry = _backbone_with(0), graph.BackboneGraph()
    call, _ = _call_of(text)
    assert entry.run(text, call, _embeds(), TRAINER_KWARGS) is None and entry.off is None
    apply_call_policy(text, CALLS, CALLS)
    assert entry.run(text, call, _embeds(), TRAINER_KWARGS) is not None and entry.off is None
    assert _captures(cuda)


def test_a_row_of_another_shape_or_a_gradient_drops_the_entry_and_its_pool_for_good(cuda):
    text, entry = _backbone_with(), graph.BackboneGraph()
    call, _ = _call_of(text)
    entry.run(text, call, _embeds(), {})
    cuda.clear()
    assert entry.run(text, call, _embeds((1, 64)), {}) is None
    assert "another shape (1, 64, 8)" in entry.off and entry.graphed is None
    assert [event[0] for event in cuda][-2:] == ["synchronize", "empty_cache"]
    assert entry.run(text, call, _embeds(), {}) is None and not _captures(cuda)
    text, entry = _backbone_with(), graph.BackboneGraph()
    entry.run(text, call, _embeds(), {})
    _wait_a_gradient(text)
    assert entry.run(text, call, _embeds(), {}) is None and "gradient" in entry.off


def test_a_change_of_what_the_embeddings_are_or_of_the_flags_is_another_shape(cuda):
    text, entry = _backbone_with(), graph.BackboneGraph()
    call, _ = _call_of(text)
    entry.run(text, call, _embeds(), {})
    assert entry.run(text, call, _embeds(requires_grad=False), {}) is None
    text, entry = _backbone_with(), graph.BackboneGraph()
    entry.run(text, call, _embeds(), {})
    assert entry.run(text, call, _embeds(), TRAINER_KWARGS) is None


def test_a_refused_capture_runs_eager_for_good_leaves_no_gradient_and_names_the_exception(monkeypatch, cuda, caplog):
    text, entry = _backbone_with(), graph.BackboneGraph()
    call, _ = _call_of(text)

    def refuse(*_, **__):
        raise RuntimeError("operation not\n permitted   when stream is capturing " + "x" * 999)

    monkeypatch.setattr(torch.cuda, "make_graphed_callables", refuse)
    assert entry.run(text, call, _embeds(), {}) is None and entry.graphed is None
    assert entry.off.startswith("capture refused, RuntimeError: operation not permitted when stream is capturing x")
    assert len(entry.off) < 70 + graph.MAX_REASON_CHARS
    assert all(parameter.grad is None for parameter in text.parameters())
    assert [event[0] for event in cuda][-2:] == ["synchronize", "empty_cache"]


def test_a_host_read_in_the_dry_run_ends_before_any_capture_but_a_wait_on_its_first_pass_does_not(cuda):
    text = _backbone_with()
    weight = next(parameter for parameter in text.parameters() if parameter.requires_grad)
    passes = []

    def reads_the_host(tensor, waits_on_its_first_call_only):
        if torch.cuda.get_sync_debug_mode() == "error" and (not waits_on_its_first_call_only or not passes):
            raise RuntimeError("called a synchronizing CUDA operation")
        passes.append(1)
        return (weight.sum() * tensor.float()).unsqueeze(-1)

    refused = graph.BackboneGraph()
    assert refused.run(text, lambda t: reads_the_host(t, False), _embeds(), {}) is None
    assert "synchronizing" in refused.off and not _captures(cuda) and ("default",) in cuda
    passes.clear()
    waits = graph.BackboneGraph()
    waits.run(text, lambda t: reads_the_host(t, True), _embeds(), {})
    assert waits.off is None and waits.graphed is not None and len(passes) == 4


def test_the_capture_takes_a_static_input_cut_from_the_callers_graph(cuda, monkeypatch):
    seen = []
    real = graph._static
    monkeypatch.setattr(graph, "_static", lambda inputs: seen.append(real(inputs)) or seen[-1])
    text, entry = _backbone_with(), graph.BackboneGraph()
    call, _ = _call_of(text)
    embeds = _embeds() * 2
    entry.run(text, call, embeds, {})
    for sample in seen:
        assert sample is not embeds and sample.shape == embeds.shape and sample.dtype == embeds.dtype
        assert sample.requires_grad and sample.is_leaf and torch.equal(sample, embeds)
    assert embeds.grad_fn is not None and embeds.grad is None


def test_the_kit_trainers_own_call_reaches_the_graph_as_its_embeddings_and_two_loss_flags(cuda, monkeypatch):
    """The call of ``DistributedSFTTrainer.compute_loss`` on the Mini composite: the fused head forwards every flag the
    trainer adds to the backbone, which the graph's gate once refused for ``return_token_accuracy``."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_VLM_FAMILIES["inkling2_loop"])
    model.config.text_config._attn_implementation = INKLING2_RELATIVE_FLEX
    model.config._attn_implementation = INKLING2_RELATIVE_FLEX
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    model.enable_input_require_grads()
    text = model.model.language_model
    apply_call_policy(text, CALLS, CALLS)
    model.forward = MethodType(fused_head.build_lce_forward(False, True), model)
    monkeypatch.setattr(fused_head, "_fused_causal_lm_loss", lambda _m, _t, hidden, *_: (hidden.float().mean(), None))
    ids = torch.randint(3, model.config.text_config.vocab_size, (1, 48), generator=torch.Generator().manual_seed(1))
    inputs = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": ids.clone()}
    trainer = object.__new__(DistributedSFTTrainer)
    trainer.model, trainer.compute_metrics, trainer.preprocess_logits_for_metrics = model, None, None
    trainer.aux_loss_enabled = False
    trainer.args = SimpleNamespace(use_liger_kernel=True, prediction_loss_only=False, loss_type="nll")
    trainer._add_trl_forward_inputs(inputs, None)
    inputs["use_cache"] = False
    seen = []

    def run(entry, owner, call, tensor, kwargs):
        seen.append((tensor, dict(kwargs), graph.refusal(owner, tensor, kwargs)))
        return call(tensor)

    monkeypatch.setattr(graph.BackboneGraph, "run", run)
    with kernel_on_cpu():
        model.train()(**inputs)
    ((embeds, kwargs, refused),) = seen
    assert embeds.shape == (1, 48, model.config.text_config.hidden_size) and embeds.requires_grad
    assert kwargs == TRAINER_KWARGS and refused is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


class TestReplayDiffers:
    """The bit check a capture must pass to be kept, on a small module with a stand-in for the replay."""

    def setup_method(self):
        torch.manual_seed(0)
        self.module = torch.nn.Linear(8, 8)
        self.parameters = list(self.module.parameters())
        self.inputs = torch.randn(1, 4, 8, requires_grad=True)

    def test_a_replay_equal_to_eager_in_every_bit_differs_in_nothing(self):
        assert graph.replay_differs(self.module, self.module, self.inputs, self.parameters) == ""
        assert all(p.grad is None for p in self.parameters)

    def test_a_replay_off_by_one_ulp_names_what_differs(self):
        def off_by_ulp(x):
            hidden = self.module(x)
            return hidden + torch.nextafter(hidden.detach(), hidden.detach() + 1) - hidden.detach()

        found = graph.replay_differs(self.module, off_by_ulp, self.inputs, self.parameters)
        assert "the hidden states" in found


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
