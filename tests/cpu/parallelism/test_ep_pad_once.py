#!/usr/bin/env python
"""W27: the two receive side wire planes are laid out at the wire width by their producer, so the transport sends them
with no pad copy. The values a layer computes stay bit for bit what the pad-copy path computes."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import halo.kernels.moe_permute as permute_module
from halo.distributed.expert_parallel.deepep import backends as backends_module
from halo.distributed.expert_parallel.deepep import dispatcher as ep_dispatcher
from halo.distributed.expert_parallel.deepep.backends import _ElasticBackend
from halo.distributed.expert_parallel.deepep.dispatcher import DeepEPCombineFunction, DeepEPDispatchFunction
from halo.kernels.moe_permute import MoEGatherPermute, MoEWeightedUnpermute, build_inv_map, gather_reduce_rows

HIDDEN, WIRE, ROWS, TOP_K = 192, 256, 40, 3


@pytest.fixture(autouse=True)
def loopback_transport(monkeypatch):
    """DeepEP's index dtype without the native extension, and a dispatcher registry no earlier test shares."""
    monkeypatch.setattr(ep_dispatcher, "deep_ep", lambda: SimpleNamespace(topk_idx_t=torch.int64))
    monkeypatch.setattr(ep_dispatcher, "_live_dispatchers", weakref.WeakValueDictionary())


def _clone(t):
    return None if t is None else t.clone()


class _Handle:
    num_recv_tokens_per_expert_list = (1,)


class _LoopbackBuffer:
    """DeepEP's buffer on one rank: each op returns what it was sent, as an allocator owned tensor."""

    def __init__(self):
        self.sent: list[torch.Tensor] = []

    def dispatch(self, x, topk_idx=None, topk_weights=None, handle=None, **_):
        assert x.is_contiguous() and x.shape[-1] == WIRE, f"the wire got shape {tuple(x.shape)} {x.stride()}"
        self.sent.append(x)
        return x.clone(), _clone(topk_idx), _clone(topk_weights), _Handle(), None

    def combine(self, x, handle=None, topk_weights=None, **_):
        assert x.is_contiguous() and x.shape[-1] == WIRE, f"the wire got shape {tuple(x.shape)} {x.stride()}"
        self.sent.append(x)
        return x.clone(), _clone(topk_weights), None


class _Backend(_ElasticBackend):
    """The elastic backend over the loopback buffer. ``pad_once=False`` is the pad copy path: the producers keep their
    own width and no plane is recognised."""

    def __init__(self, hidden_dim: int, *, pad_once: bool):
        dispatcher = SimpleNamespace(hidden_dim=hidden_dim, num_experts=1, backend=None)
        super().__init__(dispatcher)
        dispatcher.backend = self
        self.pad_once, self.buffer_log, self.plane_hits = pad_once, _LoopbackBuffer(), []
        self._arenas[0] = SimpleNamespace(buffer=self.buffer_log, capacity=ROWS)
        self.dispatcher = dispatcher

    @property
    def wire_width(self) -> int:
        return self._padded_hidden if self.pad_once else self._d.hidden_dim

    def _wire_plane(self, t):
        return super()._wire_plane(t) if self.pad_once else None

    def _pad(self, t):
        self.plane_hits.append(self._wire_plane(t) is not None)
        return super()._pad(t)


def _routing(seed: int = 0):
    """Every received row is sent to TOP_K experts, in a shuffled sorted order."""
    g = torch.Generator().manual_seed(seed)
    sorted_token_idx = torch.repeat_interleave(torch.arange(ROWS), TOP_K)[torch.randperm(ROWS * TOP_K, generator=g)]
    return sorted_token_idx, build_inv_map(sorted_token_idx, ROWS, TOP_K)


def _layer(backend: _Backend, x, weights, cotangent, routing):
    """dispatch, gather, an expert stand in, weighted unpermute, combine: the four planes of one MoE layer."""
    sorted_idx, inv_map = routing
    topk_idx = torch.zeros(ROWS, TOP_K, dtype=torch.int64)
    topk_w = torch.ones(ROWS, TOP_K)
    d = backend.dispatcher
    recv_x, *_ = DeepEPDispatchFunction.apply(x, topk_idx, topk_w, d)
    sorted_tokens = MoEGatherPermute.apply(recv_x, sorted_idx, inv_map)
    out = MoEWeightedUnpermute.apply(
        torch.tanh(sorted_tokens) * 1.5, weights, sorted_idx, inv_map, d.backend.wire_width
    )
    combined = DeepEPCombineFunction.apply(out, topk_w, _Handle(), d)
    (combined * cotangent).sum().backward()
    return recv_x, out, combined


def _run(pad_once: bool, dtype: torch.dtype):
    torch.manual_seed(1)
    # The wire holds ROWS rows both ways, so the token plane has as many.
    x = torch.randn(ROWS, HIDDEN, dtype=dtype, requires_grad=True)
    weights = torch.rand(ROWS * TOP_K, dtype=dtype, requires_grad=True)
    cotangent = torch.randn(ROWS, HIDDEN, dtype=dtype)
    backend = _Backend(HIDDEN, pad_once=pad_once)
    recv_x, out, combined = _layer(backend, x, weights, cotangent, _routing())
    return backend, x.grad, weights.grad, combined.detach(), out.detach(), recv_x.detach()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float64])
def test_a_layer_is_bit_for_bit_what_the_pad_copy_path_computes(dtype):
    _, old_x_grad, old_w_grad, old_combined, _, _ = _run(False, dtype)
    _, new_x_grad, new_w_grad, new_combined, _, _ = _run(True, dtype)

    assert torch.equal(new_combined, old_combined), "the combined output moved"
    assert torch.equal(new_x_grad, old_x_grad), "the token gradient moved"
    assert torch.equal(new_w_grad, old_w_grad), "the weight gradient moved"


def test_two_of_a_layers_four_pad_copies_are_gone():
    """The token plane and the combine's gradient come from other modules and are still copied; the combine's input and
    the dispatch's gradient are the producers' own planes, sent as they are. The order is the order of the calls."""
    old, *_ = _run(False, torch.float32)
    new, *_ = _run(True, torch.float32)

    assert old.plane_hits == [False, False, False, False]
    # dispatch forward, combine forward, combine backward, dispatch backward.
    assert new.plane_hits == [False, True, False, True]


def test_a_recognised_plane_is_sent_without_a_copy():
    backend, *_ = _run(True, torch.float32)
    combine_plane, dispatch_grad_plane = backend.buffer_log.sent[1], backend.buffer_log.sent[3]
    for plane in (combine_plane, dispatch_grad_plane):
        assert plane.shape == (ROWS, WIRE), (
            f"a plane has {plane.shape[0]} rows of {plane.shape[1]}, not {ROWS} of {WIRE}"
        )
        assert torch.count_nonzero(plane[:, HIDDEN:]) == 0, "the padding columns are not zero"


def test_the_producers_plane_is_the_storage_the_wire_reads():
    backend = _Backend(HIDDEN, pad_once=True)
    sorted_idx, inv_map = _routing()
    out = gather_reduce_rows(torch.randn(ROWS * TOP_K, HIDDEN), inv_map, out_width=WIRE)

    plane = backend._pad(out)
    assert plane.data_ptr() == out.data_ptr() and plane.shape == (ROWS, WIRE)
    assert backend.contiguous_input(out) is out
    assert sorted_idx.numel() == ROWS * TOP_K


@pytest.mark.parametrize("rows", [0, 1, 7])
def test_the_producer_keeps_its_row_count_and_zeroes_the_padding(rows):
    src = torch.randn(rows * TOP_K, HIDDEN)
    inv_map = torch.arange(rows * TOP_K).reshape(rows, TOP_K)
    padded = gather_reduce_rows(src, inv_map, out_width=WIRE)

    assert padded.shape == (rows, HIDDEN)
    assert rows == 0 or padded.stride() == (WIRE, 1)
    assert torch.equal(padded, gather_reduce_rows(src, inv_map))
    if rows:
        plane = padded.as_strided((rows, WIRE), (WIRE, 1))
        assert torch.count_nonzero(plane[:, HIDDEN:]) == 0


def test_a_view_that_is_not_a_plane_takes_the_pad_copy():
    backend = _Backend(HIDDEN, pad_once=True)
    contiguous = torch.randn(ROWS, HIDDEN)
    wider = torch.randn(ROWS, WIRE + 8)[:, :HIDDEN]
    # The wire's row stride and width, but the storage ends inside the last row's padding.
    short = torch.randn(ROWS * WIRE - (WIRE - HIDDEN)).as_strided((ROWS, HIDDEN), (WIRE, 1))
    cube = torch.randn(2, ROWS, WIRE)[..., :HIDDEN]

    for t in (contiguous, wider, short, cube):
        assert backend._wire_plane(t) is None
        padded = backend._pad(t)
        assert padded.shape[-1] == WIRE and padded.is_contiguous()
        assert torch.equal(padded[..., :HIDDEN], t)
    assert backend.contiguous_input(wider).is_contiguous()


def test_the_gradient_of_a_gather_takes_its_input_row_stride():
    """Read where autograd hands it on: a leaf's accumulated gradient is restrided to the leaf, a wire plane is not."""
    sorted_idx, inv_map = _routing()
    cotangent = torch.randn(ROWS * TOP_K, HIDDEN)
    data = torch.randn(ROWS, HIDDEN)
    wire_base = torch.zeros(ROWS, WIRE)
    wire_base[:, :HIDDEN] = data
    grads = {}
    for name, base, width in (("plain", data.clone(), HIDDEN), ("wire", wire_base, WIRE)):
        base.requires_grad_()
        tokens = base[:, :HIDDEN]
        tokens.register_hook(lambda g, name=name: grads.setdefault(name, g.detach()))
        MoEGatherPermute.apply(tokens, sorted_idx, inv_map).backward(cotangent)
        assert grads[name].stride() == (width, 1), f"{name}: {grads[name].stride()}"

    assert torch.equal(grads["wire"], grads["plain"])


def test_the_nopad_switch_gives_the_hidden_width_and_recognises_no_plane(monkeypatch):
    """What the arm schedule's ``nopad`` block runs: the producers keep the hidden width and every plane is copied."""
    backend = _Backend(HIDDEN, pad_once=True)
    plane = torch.randn(ROWS, WIRE)[:, :HIDDEN]
    assert _ElasticBackend.wire_width.fget(backend) == WIRE
    assert _ElasticBackend._wire_plane(backend, plane) is not None
    monkeypatch.setattr(backends_module, "PAD_ONCE", False)
    assert _ElasticBackend.wire_width.fget(backend) == HIDDEN
    assert _ElasticBackend._wire_plane(backend, plane) is None


def test_the_warm_up_runs_the_padded_stride():
    """The warm up hands the unpermute the wire width and the gather a wire plane view, the calls a padded layer makes."""
    seen = []
    real = gather_reduce_rows

    def spy(*args, **kwargs):
        seen.append(kwargs.get("out_width"))
        return real(*args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(permute_module, "gather_reduce_rows", spy)
        permute_module.warm_permute_kernels(ROWS, HIDDEN, TOP_K, torch.device("cpu"), torch.float32, WIRE)
    assert WIRE in seen


def test_a_layer_without_padding_never_leaves_its_hidden_width():
    backend = _Backend(WIRE, pad_once=True)
    assert backend.wire_width == WIRE and not backend._needs_pad
    t = torch.randn(ROWS, WIRE)
    assert backend._pad(t) is t and backend._wire_plane(t) is None


_KERNEL_SCRIPT = textwrap.dedent(
    """
    import torch
    from halo.kernels.moe_permute import _gather_reduce

    torch.manual_seed(0)
    hidden, wire, rows, top_k = 192, 256, 33, 3
    src = torch.randn(rows * top_k, hidden)
    inv_map = torch.randperm(rows * top_k).reshape(rows, top_k)
    inv_map[::5, -1] = rows * top_k
    weight = torch.rand(rows * top_k)
    for w in (None, weight):
        plain = _gather_reduce(src, inv_map, w, hidden)
        padded = _gather_reduce(src, inv_map, w, wire)
        plane = padded.as_strided((rows, wire), (wire, 1))
        assert torch.equal(padded, plain), "the real columns moved"
        assert torch.count_nonzero(plane[:, hidden:]) == 0, "the padding columns are not zero"
    print("kernel ok")
    """
)


def test_the_kernel_writes_the_same_real_columns_and_a_zero_tail():
    """The Triton interpreter on CPU tensors: the kernel itself, which no CPU path of the layer reaches. A child process,
    since the interpreter is fixed at the first import of triton."""
    pytest.importorskip("triton")
    done = subprocess.run(
        [sys.executable, "-c", _KERNEL_SCRIPT],
        cwd=Path(__file__).resolve().parents[3],
        env={**os.environ, "TRITON_INTERPRET": "1"},
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert done.returncode == 0 and "kernel ok" in done.stdout, done.stdout + done.stderr
