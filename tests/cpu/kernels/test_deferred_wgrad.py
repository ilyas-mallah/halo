#!/usr/bin/env python
"""``HALO_GEMMA_DEFERRED_WGRAD``: the expert weight gradient is queued by the grouped GEMM's backward and written
beside the dispatch backward's combine. Every test compares the gradients with the fused backward bit for bit, and the
event order between the main and the side stream is asserted on a recording runtime, since a CPU has no streams."""

import gc
import logging
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel import config as ep_config_module
from halo.distributed.expert_parallel.deepep import dispatcher as ep_dispatcher
from halo.distributed.expert_parallel.families.gemma4 import EPGemma4MoELayer
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.kernels import deferred_wgrad as dw
from tests.common.ep_stubs import LoopbackBackend
from tests.common.parallelism import single_process_ep_config
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

ENV = dw.DEFERRED_WGRAD_ENV
_AT_END = "fused:launched at the end of backward, not under a combine"
HIDDEN, INTER, EXPERTS = 16, 8, 3
# Rows per expert, with an expert that got none: the empty group a rank routed no token for.
GROUPS = (5, 0, 11)


def _reference_grouped_mm(mat_a, mat_b, offs=None, **_):
    """The CUDA kernel's contract on a CPU: int32 offsets, one dtype, rows of group g against ``mat_b[g]``."""
    assert offs is not None and offs.dtype == torch.int32 and mat_a.dtype == mat_b.dtype
    ends = offs.tolist()
    spans = list(zip([0, *ends[:-1]], ends, strict=True))
    if mat_a.dim() == 2 and mat_b.dim() == 3:
        return torch.cat([mat_a[s:e] @ mat_b[g] for g, (s, e) in enumerate(spans)], dim=0)
    if mat_a.dim() == 2 and mat_b.dim() == 2:
        return torch.stack([mat_a[:, s:e] @ mat_b[s:e] for s, e in spans], dim=0)
    raise AssertionError((mat_a.shape, mat_b.shape))


@pytest.fixture(autouse=True)
def _cpu_kernel_and_clean_state(monkeypatch):
    monkeypatch.setattr(F, "grouped_mm", _reference_grouped_mm)
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.setattr(dw, "_queues", {})
    monkeypatch.setattr(dw, "_live_uses", {})
    monkeypatch.setattr(dw, "_warned_reasons", set())
    monkeypatch.setattr(dw, "STATS", dw.Counter())
    monkeypatch.setattr(dw, "runtime_factory", dw.InlineRuntime)
    monkeypatch.setattr(ep_dispatcher, "deep_ep", lambda: SimpleNamespace(topk_idx_t=torch.int64))
    monkeypatch.setattr(ep_dispatcher, "_live_dispatchers", weakref.WeakValueDictionary())


class RecordingRuntime(dw.InlineRuntime):
    """The inline runtime, writing every stream call and every weight gradient kernel into one shared log."""

    log: list = []

    def current(self):
        return "main"

    def side(self):
        return "side"

    def record(self, stream):
        event = (f"event{sum(entry[0] == 'record' for entry in self.log)}", stream)
        self.log.append(("record", stream, event[0]))
        return event

    def wait(self, stream, event):
        self.log.append(("wait", stream, event[0], event[1]))

    def on(self, stream):
        log = self.log

        class _Scope:
            def __enter__(self):
                log.append(("enter", stream))

            def __exit__(self, *exc):
                log.append(("exit", stream))

        return _Scope()


def _recording(monkeypatch) -> list:
    log: list = []
    monkeypatch.setattr(RecordingRuntime, "log", log)
    monkeypatch.setattr(dw, "runtime_factory", RecordingRuntime)
    real = dw.grouped_mm_grads

    def logged(mat_a, mat_b, grad_output, offs, needs_a, needs_b):
        log.append(("wgrad" if needs_b and not needs_a else "dgrad",))
        return real(mat_a, mat_b, grad_output, offs, needs_a, needs_b)

    monkeypatch.setattr(dw, "grouped_mm_grads", logged)
    return log


def _offs() -> torch.Tensor:
    return torch.tensor(GROUPS, dtype=torch.int64).cumsum(0)


class _GemmaLayer(EPGemma4MoELayer):
    """The Gemma EP layer's expert FFN and projection hook over two bf16 expert banks, with no dispatcher."""

    def __init__(self, *, experts_fsdp_managed: bool = False, dtype=torch.bfloat16):
        nn.Module.__init__(self)
        self.ep_config = SimpleNamespace(experts_fsdp_managed=experts_fsdp_managed)
        self._lowp = None
        self._lowp_weight_cacheable = True
        self._expert_lora_attrs = frozenset()
        self._expert_adapters_enabled = False
        self._fused_glu_mul = None
        self.act_fn = F.silu
        self.experts_per_rank = EXPERTS
        generator = torch.Generator().manual_seed(7)
        self.gate_up_proj = nn.Parameter(torch.randn(EXPERTS, HIDDEN, 2 * INTER, generator=generator).to(dtype))
        self.down_proj = nn.Parameter(torch.randn(EXPERTS, INTER, HIDDEN, generator=generator).to(dtype))

    def run(self, tokens: torch.Tensor) -> torch.Tensor:
        return self._grouped_expert_ffn(tokens, _offs(), torch.empty(0), tokens.dtype)


def _tokens(seed: int = 1) -> torch.Tensor:
    rows = sum(GROUPS)
    return torch.randn(rows, HIDDEN, generator=torch.Generator().manual_seed(seed)).bfloat16().requires_grad_()


def _backward(layer: _GemmaLayer, tokens: torch.Tensor, seed: int = 3) -> None:
    out = layer.run(tokens)
    out.backward(torch.randn(out.shape, generator=torch.Generator().manual_seed(seed)).bfloat16())


def _grads(layer: _GemmaLayer, tokens: torch.Tensor) -> dict[str, torch.Tensor]:
    return {
        "tokens": tokens.grad.clone(),
        "gate_up_proj": layer.gate_up_proj.grad.clone(),
        "down_proj": layer.down_proj.grad.clone(),
    }


def _fused_grads(monkeypatch, backwards: int = 1) -> dict[str, torch.Tensor]:
    monkeypatch.delenv(ENV, raising=False)
    layer, tokens = _GemmaLayer(), _tokens()
    for step in range(backwards):
        _backward(layer, tokens, seed=3 + step)
    return _grads(layer, tokens)


def _assert_equal(got: dict, expected: dict) -> None:
    for name, tensor in expected.items():
        assert torch.equal(got[name], tensor), name
        assert got[name].dtype == tensor.dtype and got[name].stride() == tensor.stride(), name


def test_the_deferred_gradients_equal_the_fused_ones_bit_for_bit(monkeypatch):
    expected = _fused_grads(monkeypatch)
    monkeypatch.setenv(ENV, "1")
    layer, tokens = _GemmaLayer(), _tokens()
    _backward(layer, tokens)
    _assert_equal(_grads(layer, tokens), expected)
    assert dw.STATS["deferred"] == 2, dw.STATS
    # No dispatch backward in this graph, so the end of backward launched the queue.
    assert [key for key in dw.STATS if key.startswith("fused")] == [_AT_END], dw.STATS


def test_a_second_backward_adds_onto_the_existing_gradient_as_autograd_does(monkeypatch):
    expected = _fused_grads(monkeypatch, backwards=3)
    monkeypatch.setenv(ENV, "1")
    layer, tokens = _GemmaLayer(), _tokens()
    for step in range(3):
        _backward(layer, tokens, seed=3 + step)
    _assert_equal(_grads(layer, tokens), expected)
    assert dw.STATS["deferred"] == 6, dw.STATS


@pytest.mark.parametrize("spelling", [None, "", "0", "off", "false"])
def test_with_the_switch_off_no_queue_exists_and_the_fused_function_runs(monkeypatch, spelling):
    if spelling is not None:
        monkeypatch.setenv(ENV, spelling)
    monkeypatch.setattr(dw, "deferred_grouped_mm", lambda *args, **kwargs: pytest.fail("deferred path ran"))
    monkeypatch.setattr("halo.distributed.expert_parallel.families.gemma4.deferred_grouped_mm", dw.deferred_grouped_mm)
    layer, tokens = _GemmaLayer(), _tokens()
    _backward(layer, tokens)
    assert dw._queues == {} and dw._live_uses == {} and not dw.STATS
    assert layer.gate_up_proj.grad is not None and layer.down_proj.grad is not None


def test_the_end_of_backward_callback_writes_what_no_dispatch_backward_launched(monkeypatch):
    expected = _fused_grads(monkeypatch)
    monkeypatch.setenv(ENV, "1")
    log = _recording(monkeypatch)
    layer, tokens = _GemmaLayer(), _tokens()
    _backward(layer, tokens)
    _assert_equal(_grads(layer, tokens), expected)
    assert dw.STATS[_AT_END] == 1, dw.STATS
    kinds = [entry[0] for entry in log]
    assert kinds.count("wgrad") == 2 and kinds[-1] == "wait", log
    queue = dw._queues[torch.device("cpu")]
    assert not queue.pending and not queue.inflight and not queue.armed and queue.main is None


class _Dispatch(torch.autograd.Function):
    """A dispatch whose backward is the real ``_dispatch_backward`` over a logging combine."""

    @staticmethod
    def forward(ctx, x, log):
        ctx.dispatcher = SimpleNamespace(
            backend=SimpleNamespace(dispatch_backward=lambda g, w, handle: _combine(log, g))
        )
        ctx.handle, ctx.input_dtype = "handle", x.dtype
        return x.clone()

    @staticmethod
    def backward(ctx, grad_recv_x):
        grad_x, _ = ep_dispatcher._dispatch_backward(ctx, grad_recv_x, None)
        return grad_x, None


def _combine(log: list, grad: torch.Tensor):
    log.append(("combine",))
    return grad.clone(), None


def test_the_side_stream_runs_between_the_ready_event_and_the_done_event_around_the_combine(monkeypatch):
    expected = _fused_grads(monkeypatch)
    monkeypatch.setenv(ENV, "1")
    log = _recording(monkeypatch)
    layer, leaf = _GemmaLayer(), _tokens()
    out = layer.run(_Dispatch.apply(leaf, log))
    out.backward(torch.randn(out.shape, generator=torch.Generator().manual_seed(3)).bfloat16())
    assert log == [
        ("dgrad",),
        ("dgrad",),
        ("record", "main", "event0"),
        ("wait", "side", "event0", "main"),
        ("enter", "side"),
        ("wgrad",),
        ("wgrad",),
        ("exit", "side"),
        ("record", "side", "event1"),
        ("combine",),
        ("wait", "main", "event1", "side"),
    ], log
    queue = dw._queues[torch.device("cpu")]
    assert not queue.pending and not queue.inflight
    assert not [key for key in dw.STATS if key.startswith("fused")], dw.STATS
    _assert_equal(_grads(layer, leaf), expected)


def test_mode_two_records_the_ready_event_before_the_combine_and_launches_after_it(monkeypatch):
    expected = _fused_grads(monkeypatch)
    monkeypatch.setenv(ENV, "2")
    log = _recording(monkeypatch)
    layer, leaf = _GemmaLayer(), _tokens()
    out = layer.run(_Dispatch.apply(leaf, log))
    out.backward(torch.randn(out.shape, generator=torch.Generator().manual_seed(3)).bfloat16())
    assert log == [
        ("dgrad",),
        ("dgrad",),
        ("record", "main", "event0"),
        ("combine",),
        ("wait", "side", "event0", "main"),
        ("enter", "side"),
        ("wgrad",),
        ("wgrad",),
        ("exit", "side"),
        ("record", "side", "event1"),
        ("wait", "main", "event1", "side"),
    ], log
    assert not [key for key in dw.STATS if key.startswith("fused")], dw.STATS
    _assert_equal(_grads(layer, leaf), expected)


@pytest.mark.parametrize(
    ("spelling", "mode"), [(None, 0), ("", 0), ("0", 0), ("off", 0), ("1", 1), ("true", 1), ("on", 1), ("2", 2)]
)
def test_the_switch_spellings(monkeypatch, spelling, mode):
    if spelling is not None:
        monkeypatch.setenv(ENV, spelling)
    assert dw.deferred_wgrad_mode() == mode and dw.deferred_wgrad_enabled() is bool(mode)


def test_the_first_deferral_logs_one_line_naming_the_mode_and_the_connection_count(monkeypatch, caplog):
    monkeypatch.setenv(ENV, "2")
    monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "8")
    with caplog.at_level(logging.INFO, logger=dw.logger.name):
        for _ in range(2):
            layer, tokens = _GemmaLayer(), _tokens()
            _backward(layer, tokens)
    lines = [r.getMessage() for r in caplog.records if "side stream beside" in r.getMessage()]
    assert len(lines) == 1 and f"{ENV}=2" in lines[0] and "CUDA_DEVICE_MAX_CONNECTIONS=8" in lines[0], lines


def test_the_input_gradient_is_computed_before_the_weight_gradient_is_queued(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    log = _recording(monkeypatch)
    layer, tokens = _GemmaLayer(), _tokens()
    _backward(layer, tokens)
    kinds = [entry[0] for entry in log if entry[0] in ("dgrad", "wgrad")]
    assert kinds[:2] == ["dgrad", "dgrad"], kinds  # both expert nodes' input gradients first, on the main stream
    assert kinds[2:] == ["wgrad", "wgrad"], kinds


def test_two_live_forward_uses_of_one_weight_keep_both_fused(monkeypatch):
    def step(switch: str):
        monkeypatch.setenv(ENV, switch)
        layer, tokens = _GemmaLayer(), _tokens()
        first, second = layer.run(tokens), layer.run(tokens * 2)
        (first.float().sum() + second.float().square().mean()).backward()
        return layer

    reference, deferred = step("0"), step("1")
    assert torch.equal(deferred.gate_up_proj.grad, reference.gate_up_proj.grad)
    assert torch.equal(deferred.down_proj.grad, reference.down_proj.grad)
    assert dw.STATS["deferred"] == 0 and dw.STATS["fused:the weight has two live forward uses"] == 2, dw.STATS


def test_a_graph_freed_without_a_backward_does_not_hold_the_weight_fused_forever(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    layer, tokens = _GemmaLayer(), _tokens()
    layer.run(tokens)  # a grad enabled forward nobody calls backward on
    gc.collect()
    _backward(layer, tokens)
    assert dw.STATS["deferred"] == 2, dw.STATS


@pytest.mark.parametrize(
    ("reason", "build"),
    [
        ("FSDP2 manages the experts", lambda: _GemmaLayer(experts_fsdp_managed=True)),
        # fp32 master weights under bf16 compute: the cast node sits between the parameter and the GEMM.
        ("the weight is not a plain parameter of the compute dtype", lambda: _GemmaLayer(dtype=torch.float32)),
    ],
)
def test_a_layer_the_lever_does_not_cover_keeps_the_fused_backward_and_says_so(monkeypatch, caplog, reason, build):
    monkeypatch.setenv(ENV, "1")
    layer, tokens = build(), _tokens()
    with caplog.at_level(logging.WARNING, logger=dw.logger.name):
        layer.run(tokens).float().sum().backward()
    assert dw.STATS[f"fused:{reason}"] == 2 and dw.STATS["deferred"] == 0, dw.STATS
    assert layer.gate_up_proj.grad is not None and layer.down_proj.grad is not None
    assert sum(reason in record.getMessage() for record in caplog.records) == 1


def test_a_weight_with_a_gradient_hook_keeps_the_fused_backward(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    layer, tokens = _GemmaLayer(), _tokens()
    seen = []
    layer.down_proj.register_hook(lambda grad: seen.append(grad.shape))
    _backward(layer, tokens)
    assert seen and dw.STATS["deferred"] == 1 and dw.STATS["fused:the weight carries a gradient hook"] == 1


def test_the_warmup_never_defers_and_still_returns_the_weight_gradients(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    layer = _GemmaLayer()
    layer.ep_size = 1
    layer.experts_per_rank = EXPERTS
    layer.expert_named_params = lambda: [("gate_up_proj", layer.gate_up_proj), ("down_proj", layer.down_proj)]
    layer._base_expert_named_params = lambda: layer.expert_named_params()
    layer._lowp = None
    seen = {}
    real = torch.autograd.grad

    def grad(outputs, inputs, **kwargs):
        result = real(outputs, inputs, **kwargs)
        seen["grads"] = result
        return result

    with patch("torch.autograd.grad", grad):
        layer._warm_expert_gemm(torch.device("cpu"), torch.bfloat16, HIDDEN)
    assert all(g is not None for g in seen["grads"]), "a warm-up that defers returns no weight gradient"
    assert dw.STATS["deferred"] == 0 and layer._deferred_wgrad_paused is False


def test_a_layer_short_of_memory_keeps_the_fused_backward(monkeypatch):
    expected = _fused_grads(monkeypatch)
    monkeypatch.setenv(ENV, "1")

    class Tight(dw.InlineRuntime):
        def headroom_bytes(self):
            return dw.HEADROOM_RESERVE_BYTES  # nothing beyond the reserve

    monkeypatch.setattr(dw, "runtime_factory", Tight)
    layer, tokens = _GemmaLayer(), _tokens()
    _backward(layer, tokens)
    _assert_equal(_grads(layer, tokens), expected)
    assert dw.STATS["fused:not enough free memory for the retained tensors"] == 2 and dw.STATS["deferred"] == 0


def test_the_retained_bytes_of_a_job_are_its_two_operands_and_the_temporary_gradient():
    layer, tokens = _GemmaLayer(), _tokens()
    rows = sum(GROUPS)
    job = dw.WgradJob(layer.gate_up_proj, tokens, torch.empty(rows, 2 * INTER, dtype=torch.bfloat16), _offs().int())
    assert job.retained_bytes == 2 * (rows * HIDDEN + rows * 2 * INTER + EXPERTS * HIDDEN * 2 * INTER)


def test_a_double_backward_keeps_the_fused_path(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    layer, tokens = _GemmaLayer(), _tokens()
    out = layer.run(tokens)
    torch.autograd.grad(out.float().sum(), [tokens], create_graph=True, allow_unused=True)
    assert dw.STATS["deferred"] == 0 and dw.STATS["fused:double backward"] == 2, dw.STATS


def _live_gemma_step(*, deferred: bool):
    """One training step of the tiny Gemma 4 text model with its EP layers on the grouped GEMM and a loopback transport,
    the real dispatch and combine autograd functions in the graph. Returns the loss and every parameter's gradient."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["gemma4_text"]).to(torch.bfloat16).train()
    config = single_process_ep_config(use_grouped_gemm=True, experts_fsdp_managed=False)
    with patch.object(ep_config_module, "supports_grouped_mm", return_value=True):
        apply_ep_layers(model, config)
    log: list = []
    layers = named_ep_layers(model)
    assert layers and all(isinstance(layer, EPGemma4MoELayer) and layer._use_grouped_mm for _, layer in layers)
    for _, layer in layers:
        layer.dispatcher._noop = False
        layer.dispatcher.backend = LoopbackBackend(layer.dispatcher, log)
    ids = torch.randint(0, 100, (2, 8), generator=torch.Generator().manual_seed(5))
    with patch.dict("os.environ", {ENV: "1" if deferred else "0"}):
        loss = model(input_ids=ids).logits.float().square().mean()
        loss.backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    experts = {n for n, _ in model.named_parameters() if "gate_up_proj" in n or "down_proj" in n}
    return loss.detach(), grads, experts, log


def test_a_tiny_gemma_training_step_has_bit_equal_gradients_with_the_switch_on():
    loss, grads, experts, _ = _live_gemma_step(deferred=False)
    assert not dw.STATS
    loss_on, grads_on, _, log = _live_gemma_step(deferred=True)
    assert experts and set(grads) == set(grads_on)
    assert torch.equal(loss, loss_on)
    for name, grad in grads.items():
        assert torch.equal(grad, grads_on[name]), name
    layers = len({entry[2] for entry in log if entry[0] == "dispatch_backward"})
    assert dw.STATS["deferred"] == 2 * layers and layers >= 1, dw.STATS
    assert not [key for key in dw.STATS if key.startswith("fused")], dw.STATS


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
