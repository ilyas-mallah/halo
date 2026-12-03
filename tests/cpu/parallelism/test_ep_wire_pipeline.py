#!/usr/bin/env python
"""The chunked dispatch pipeline (``HALO_EP_WIRE_CHUNKS``, lead W8) hands every token to the same expert as the
whole-span path, combines it back to the same position, and issues the next chunk's dispatch before this chunk's
combine, which is the overlap it exists for."""

import contextlib
import weakref
from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch

import halo.distributed.expert_parallel.moe_layer.layer as layer_module
import halo.distributed.expert_parallel.moe_layer.wire_pipeline as wire_module
from halo.distributed.expert_parallel.deepep import backends as backends_mod
from halo.distributed.expert_parallel.deepep import dispatcher as ep_dispatcher
from halo.distributed.expert_parallel.deepep.backends import _LegacyBackend
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.moe_layer.wire_pipeline import MIN_CHUNK_ROWS, chunk_bounds, wire_chunks
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from tests.common.ep_stubs import LoopbackBackend
from tests.common.memory import LiveTensorBytes, host_peak_rss_gib, reset_host_peak_rss
from tests.common.parallelism import single_process_ep_config
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

FAMILY = "nemotron_h"
BATCH, SEQ = 2, 8


@pytest.fixture(autouse=True)
def loopback_transport(monkeypatch):
    """DeepEP's index dtype without the native extension, and a dispatcher registry no earlier test shares."""
    monkeypatch.setattr(ep_dispatcher, "deep_ep", lambda: SimpleNamespace(topk_idx_t=torch.int64))
    monkeypatch.setattr(ep_dispatcher, "_live_dispatchers", weakref.WeakValueDictionary())


def _model(chunks: int | None, log: list, monkeypatch) -> torch.nn.Module:
    """The tiny model with every MoE layer on a loopback transport, so a dispatch really happens with no group.
    ``chunks=None`` leaves the layer's own gate, which is off at one rank."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[FAMILY]).train()
    apply_ep_layers(model, single_process_ep_config())
    layers = named_ep_layers(model)
    assert layers, "the EP patch wrapped no MoE block"
    for _, layer in layers:
        layer.dispatcher._noop = False
        layer.dispatcher.backend = LoopbackBackend(layer.dispatcher, log)
    if chunks is not None:
        monkeypatch.setattr(layer_module, "wire_chunks", lambda rows, ep_size: chunks)
    return model


def _microbatch(model: torch.nn.Module) -> torch.Tensor:
    vocab_size = model.get_input_embeddings().num_embeddings
    return torch.randint(0, vocab_size, (BATCH, SEQ), generator=torch.Generator().manual_seed(1))


def _loss(logits: dict, model: torch.nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    logits[id(model)] = model(input_ids=input_ids).logits
    return logits[id(model)].float().square().mean()


def _ops_by_layer(log: list) -> dict[int, list[str]]:
    ops = defaultdict(list)
    for op, dispatcher, _ in log:
        ops[id(dispatcher)].append(op)
    return ops


def test_a_chunked_forward_after_an_unchunked_one_keeps_its_buffer_set_state(monkeypatch):
    """The arm schedule runs the whole-span path (priority flag set after its first forward) and then chunks: the two
    states are different attributes, so the chunked path still finds its set of warmed buffer sets."""
    count = {"now": 1}
    model = _model(None, [], monkeypatch)
    monkeypatch.setattr(layer_module, "wire_chunks", lambda rows, ep_size: count["now"])
    input_ids = _microbatch(model)
    _loss({}, model, input_ids).backward()
    count["now"] = 2
    _loss({}, model, input_ids).backward()
    for _, layer in named_ep_layers(model):
        assert isinstance(layer._wire_warm, set)


@pytest.mark.parametrize("chunks", [2, 3, 5])
def test_a_chunked_layer_matches_the_whole_span_path(chunks, monkeypatch):
    """The same rows, the same experts, the same order: the pipeline only moves where the wire sits."""
    chunked = _model(chunks, [], monkeypatch)
    whole = _model(None, [], monkeypatch)
    input_ids = _microbatch(chunked)
    logits = {}
    _loss(logits, chunked, input_ids).backward()
    _loss(logits, whole, input_ids).backward()

    torch.testing.assert_close(logits[id(chunked)], logits[id(whole)], rtol=0, atol=0)
    for (name, param), (_, expected) in zip(chunked.named_parameters(), whole.named_parameters(), strict=True):
        assert (param.grad is None) == (expected.grad is None), name
        if param.grad is not None:
            torch.testing.assert_close(param.grad, expected.grad, rtol=0, atol=0, msg=name)


def test_the_next_chunks_dispatch_issues_before_this_chunks_combine(monkeypatch):
    """The overlap in one assertion: two dispatches go out before the first combine, and every combine follows the
    dispatch of its own chunk."""
    log = []
    model = _model(3, log, monkeypatch)
    with torch.no_grad():
        model(input_ids=_microbatch(model))

    expected = [
        "dispatch_forward",
        "dispatch_forward",
        "combine_forward",
        "dispatch_forward",
        "combine_forward",
        "combine_forward",
    ]
    for ops in _ops_by_layer(log).values():
        assert ops == expected


def test_each_chunk_dispatches_on_the_other_buffer_set(monkeypatch):
    log = []
    model = _model(2, log, monkeypatch)
    with torch.no_grad():
        model(input_ids=_microbatch(model))

    for _, layer in named_ep_layers(model):
        assert layer.dispatcher.backend.slots[:4] == [0, 1, 0, 1]


def test_the_chunk_count_follows_the_env_and_the_row_floor(monkeypatch):
    """Off at one rank, where the dispatch is the identity, and off where the rows do not fill two chunks."""
    monkeypatch.setattr(wire_module, "WIRE_CHUNKS", 4)
    assert wire_chunks(4 * MIN_CHUNK_ROWS, 8) == 4
    assert wire_chunks(3 * MIN_CHUNK_ROWS, 8) == 3
    assert wire_chunks(2 * MIN_CHUNK_ROWS - 1, 8) == 1
    assert wire_chunks(64 * MIN_CHUNK_ROWS, 1) == 1


def test_wire2_at_1024_rows_a_rank_is_one_chunk(monkeypatch):
    """At 1024x1 a rank holds 1,024 rows, so ``wire2`` there runs the whole span path: an A/A control, not W8."""
    monkeypatch.setattr(wire_module, "WIRE_CHUNKS", 2)
    assert MIN_CHUNK_ROWS == 1024
    assert wire_chunks(1024, 8) == 1
    assert wire_chunks(2048, 8) == 2


def test_the_dispatch_span_opens_inside_the_side_stream(monkeypatch):
    """A span's CUDA events record on the current stream, so the dispatch span must open inside the stream's issue."""
    inside, seen = [False], []

    class Stream:
        def issue(self, slot, call):
            inside[0] = True
            try:
                return call()
            finally:
                inside[0] = False

        def wait(self, slot, received):
            return received

    @contextlib.contextmanager
    def spans(label):
        seen.append((label, inside[0]))
        yield

    monkeypatch.setattr(wire_module.WirePipeline, "_side_stream", lambda self, flat: Stream())
    model = _model(2, [], monkeypatch)
    for _, layer in named_ep_layers(model):
        layer._perf = spans
    with torch.no_grad():
        model(input_ids=_microbatch(model))
        seen.clear()
        model(input_ids=_microbatch(model))
    dispatches = [on_stream for label, on_stream in seen if label == "ep.dispatch"]
    assert dispatches and all(dispatches)
    assert not any(on_stream for label, on_stream in seen if label != "ep.dispatch")


@pytest.mark.parametrize(("rows", "chunks"), [(16, 2), (16, 3), (7, 2), (49_152, 3), (49_152, 2)])
def test_the_chunks_cover_every_row_once(rows, chunks):
    """No gap and no empty chunk: an empty one would pay a dispatch and a combine for nothing."""
    bounds = chunk_bounds(rows, chunks)
    assert bounds[0][0] == 0 and bounds[-1][1] == rows
    assert all(end > start for start, end in bounds)
    sizes = [end - start for start, end in bounds]
    assert max(sizes) - min(sizes) <= 1


def test_the_chunked_path_holds_one_extra_chunk_of_tensors_at_most(monkeypatch):
    """What the second buffer set costs, in bytes: one chunk's receive and its expert output. A chunk's tensors that
    outlived their combine would show here, and the ledger would have to price them."""
    whole = _model(None, [], monkeypatch)
    chunked = _model(2, [], monkeypatch)
    input_ids = _microbatch(whole)

    reset_host_peak_rss()
    with LiveTensorBytes() as base:
        whole(input_ids=input_ids)
    base_rss = host_peak_rss_gib()
    reset_host_peak_rss()
    with LiveTensorBytes() as head:
        chunked(input_ids=input_ids)
    head_rss = host_peak_rss_gib()

    hidden = chunked.get_input_embeddings().embedding_dim
    itemsize = next(whole.parameters()).element_size()
    one_chunk = (BATCH * SEQ // 2) * hidden * itemsize
    print(
        f"W8 memory, chunks 1 against 2: peak live tensors {base.peak} B against {head.peak} B, "
        f"host peak RSS {base_rss:.3f} GiB against {head_rss:.3f} GiB, one chunk {BATCH * SEQ // 2} rows of "
        f"{hidden} = {one_chunk} B"
    )
    assert head.peak <= base.peak + 4 * one_chunk, (
        f"the chunked path held {head.peak} B against {base.peak} B for the whole-span path, past the four chunk "
        f"sized tensors a chunk in flight needs"
    )
    assert head_rss <= base_rss + 0.5, f"host peak RSS {base_rss:.3f} against {head_rss:.3f} GiB"


class _SizedBuffer:
    """An ``ElasticBuffer`` that keeps DeepEP's size assert: a handle carries the capacity it was dispatched with, and
    a handle reuse on a buffer built smaller raises as ``buffer.hpp`` does. Every token stays on its rank."""

    built: list = []

    def __init__(self, group, *, num_max_tokens_per_rank: int, **kwargs):
        self.capacity = num_max_tokens_per_rank
        _SizedBuffer.built.append(num_max_tokens_per_rank)

    def get_theoretical_num_sms(self, num_experts, num_topk):
        return 24

    def _fits(self, handle) -> None:
        if handle.capacity > self.capacity:
            raise RuntimeError(
                f"Assertion exception (fake buffer.hpp): get_dispatch_buffer_size({handle.capacity}, ...) <= "
                f"num_buffer_bytes of a buffer built for {self.capacity} tokens/rank"
            )

    def dispatch(
        self, x, *, handle=None, topk_idx=None, topk_weights=None, num_experts=0, num_max_tokens_per_rank=0, **_
    ):
        if handle is not None:
            self._fits(handle)
            return x.clone(), None, None, handle, None
        assert x.shape[0] <= num_max_tokens_per_rank <= self.capacity
        counts = torch.bincount(topk_idx[topk_idx >= 0], minlength=num_experts).tolist()
        handle = SimpleNamespace(capacity=num_max_tokens_per_rank, num_recv_tokens_per_expert_list=counts)
        return x.clone(), topk_idx.clone(), topk_weights.clone(), handle, None

    def combine(self, x, *, handle, topk_weights=None, **_):
        self._fits(handle)
        return x.clone(), None if topk_weights is None else topk_weights.clone(), None


def _elastic_model(monkeypatch, *, use_reentrant: bool | None) -> torch.nn.Module:
    """The tiny model on the real elastic backend over :class:`_SizedBuffer`, sized as the J1 launch sized its sets:
    each arena takes 1.5 times the rows its first dispatch carried, so a chunk's set is half the whole span's."""
    _SizedBuffer.built = []
    monkeypatch.setattr(backends_mod, "deep_ep", lambda: SimpleNamespace(ElasticBuffer=_SizedBuffer))
    monkeypatch.setattr(backends_mod._Arena, "_registry", {})
    monkeypatch.setattr(backends_mod, "has_process_group", lambda: False)
    monkeypatch.setattr(backends_mod, "_deepep_env_configured", True)
    monkeypatch.setattr(backends_mod, "arena_capacity", lambda needed, **wire: needed * 3 // 2)
    monkeypatch.setattr(backends_mod._ElasticBackend, "_resolve_capacity", lambda self, rows, top_k: rows)
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[FAMILY]).train()
    apply_ep_layers(model, single_process_ep_config())
    for _, layer in named_ep_layers(model):
        layer.dispatcher._noop = False
        layer.dispatcher.backend = backends_mod._ElasticBackend(layer.dispatcher)
    if use_reentrant is not None:
        enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": use_reentrant})
    return model


@pytest.mark.parametrize("use_reentrant", [None, False, True], ids=["no_gc", "non_reentrant", "reentrant"])
def test_a_chunks_backward_runs_on_the_buffer_set_its_forward_used(use_reentrant, monkeypatch):
    """The J1 arm order: whole span, then two chunks, then whole span. Set 0 is built for the whole span and set 1 for
    a chunk, so a backward that replays chunk 0's handle on set 1 trips the size assert, and a closing whole span
    forward that stayed on set 1 grows it."""
    model = _elastic_model(monkeypatch, use_reentrant=use_reentrant)
    chunks = {"now": 1}
    monkeypatch.setattr(layer_module, "wire_chunks", lambda rows, ep_size: chunks["now"])
    input_ids = _microbatch(model)
    rows = BATCH * SEQ
    for now in (1, 2, 1):
        chunks["now"] = now
        _loss({}, model, input_ids).backward()
    assert sorted(set(_SizedBuffer.built)) == [rows // 2 * 3 // 2, rows * 3 // 2]
    assert len(_SizedBuffer.built) == 2, f"a set grew past its first build: {_SizedBuffer.built}"


def test_a_transport_with_one_buffer_set_refuses_a_second():
    """The legacy V1 buffer is one fixed chunked pipeline, so a second set is refused by name, not ignored."""
    with pytest.raises(NotImplementedError, match="_LegacyBackend"):
        _LegacyBackend.__new__(_LegacyBackend).select_slot(1)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
