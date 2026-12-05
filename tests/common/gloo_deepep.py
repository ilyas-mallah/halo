"""A DeepEP ``ElasticBuffer`` stand-in that moves real tokens between gloo ranks, for CPU tests of the dispatch path:
rows go to the ranks owning their experts, a combine sums them back, a handle replays the layout. One instance is one
buffer, as the lane test needs: two lanes' buffers never share a handle."""

from __future__ import annotations

import weakref
from types import SimpleNamespace

import torch
import torch.distributed as dist

from halo.distributed.expert_parallel.deepep import backends as backends_mod
from halo.distributed.expert_parallel.deepep import dispatcher as dispatcher_mod
from halo.distributed.expert_parallel.deepep.capacity import capacity_scope, ep_dispatch_capacity


class _Handle:
    """The layout of one dispatch: the source rows sent to each rank and the rows received from each."""

    def __init__(self, buffer, send_rows, send_counts, recv_counts, num_tokens, num_recv_per_expert):
        self.buffer = buffer
        self.send_rows = send_rows
        self.send_counts = send_counts
        self.recv_counts = recv_counts
        self.num_tokens = num_tokens
        self.num_recv_tokens_per_expert_list = num_recv_per_expert


def _exchange(rows: torch.Tensor, send_counts: list[int], recv_counts: list[int], group) -> torch.Tensor:
    out = rows.new_empty((sum(recv_counts), *rows.shape[1:]))
    dist.all_to_all_single(
        out, rows.contiguous(), output_split_sizes=recv_counts, input_split_sizes=send_counts, group=group
    )
    return out


class GlooElasticBuffer:
    created: list = []

    def __init__(self, group, *, num_max_tokens_per_rank, hidden, num_topk, **_):
        self.group, self.hidden, self.capacity = group, hidden, num_max_tokens_per_rank
        self.dispatches = 0
        GlooElasticBuffer.created.append(self)

    def get_theoretical_num_sms(self, num_experts, num_topk):
        return 24

    def destroy(self):
        pass

    def dispatch(self, x, topk_idx=None, topk_weights=None, num_experts=None, handle=None, **_):
        self.dispatches += 1
        if handle is not None:
            return self._send_by_handle(x, handle)
        ranks = dist.get_world_size(self.group)
        per_rank = num_experts // ranks
        owner = torch.where(topk_idx >= 0, topk_idx // per_rank, -1)
        send_rows, payload = [], []
        for dest in range(ranks):
            mine = owner == dest
            rows = mine.any(dim=1).nonzero().flatten()
            send_rows.append(rows)
            local = torch.where(mine[rows], topk_idx[rows] - dest * per_rank, -1)
            weights = torch.where(mine[rows], topk_weights[rows], torch.zeros_like(topk_weights[rows]))
            payload.append((x[rows], local, weights))
        send_counts = [len(rows) for rows in send_rows]
        recv_counts = _exchange(torch.tensor(send_counts), [1] * ranks, [1] * ranks, self.group).tolist()
        recv_x, recv_idx, recv_w = (
            _exchange(torch.cat([p[i] for p in payload]), send_counts, recv_counts, self.group) for i in range(3)
        )
        per_expert = torch.bincount(recv_idx[recv_idx >= 0], minlength=per_rank).tolist()
        handle = _Handle(self, send_rows, send_counts, recv_counts, x.shape[0], per_expert)
        return recv_x, recv_idx, recv_w, handle, None

    def _send_by_handle(self, x, handle):
        rows = torch.cat([x[r] for r in handle.send_rows])
        return _exchange(rows, handle.send_counts, handle.recv_counts, self.group), None, None, handle, None

    def combine(self, x, handle=None, topk_weights=None, **_):
        assert handle.buffer is self, "a handle is combined through the buffer that dispatched it"
        self.dispatches += 1

        def reduce(rows):
            back = _exchange(rows, handle.recv_counts, handle.send_counts, self.group)
            out = rows.new_zeros((handle.num_tokens, *rows.shape[1:]))
            return out.index_add_(0, torch.cat(handle.send_rows), back)

        return reduce(x), None if topk_weights is None else reduce(topk_weights), None


def _cpu_capacity(self, num_tokens: int, num_topk: int) -> int:
    """``_ElasticBackend._resolve_capacity`` with its all-reduce on a CPU tensor."""
    group_id = id(self._d.dispatch_group)
    cached = capacity_scope.lookup(group_id, num_topk)
    if cached is not None:
        assert num_tokens <= cached, f"{num_tokens} tokens over the cached capacity {cached}"
        return cached
    cap = torch.tensor([num_tokens], dtype=torch.int64)
    dist.all_reduce(cap, op=dist.ReduceOp.MAX, group=self._d.dispatch_group)
    needed = ep_dispatch_capacity(int(cap.item()))
    capacity_scope.store(self._d.dispatch_group, group_id, num_topk, needed)
    return needed


def install_gloo_deepep(patcher) -> None:
    """Route the EP dispatcher through :class:`GlooElasticBuffer` on ``patcher`` (a ``pytest.MonkeyPatch``)."""
    GlooElasticBuffer.created = []
    fake = SimpleNamespace(ElasticBuffer=GlooElasticBuffer, topk_idx_t=torch.int64)
    patcher.setattr(backends_mod, "deep_ep", lambda: fake)
    patcher.setattr(dispatcher_mod, "deep_ep", lambda: fake)
    patcher.setattr(dispatcher_mod, "deep_ep_available", lambda: True)
    patcher.setattr(backends_mod._Arena, "_registry", {})
    patcher.setattr(backends_mod._ElasticBackend, "_resolve_capacity", _cpu_capacity)
    patcher.setattr(dispatcher_mod, "_live_dispatchers", weakref.WeakValueDictionary())
    patcher.setenv("EP_DISABLE_GIN", "1")
    capacity_scope.clear()
