"""Reading each replicated checkpoint tensor once per node and broadcasting it, in place of one read per rank."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable

import torch
import torch.distributed as dist

from halo.runtime.collectives import combine_across_ranks, nccl_safe_broadcast
from halo.runtime.ranks import get_local_world_size, is_multi_rank_run

logger = logging.getLogger(__name__)

# "1" has global rank 0 read the replicated tensors and the other ranks of a single node receive them; unset, every
# rank reads its own copy.
READ_ONCE_ENV = "HALO_REPLICATED_READ_ONCE"
DTYPES = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "I64": torch.int64,
    "I32": torch.int32,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}
# (model key, shape, safetensors dtype name)
Entry = tuple[str, tuple[int, ...], str]


def read_once_enabled() -> bool:
    """Whether this rank offers its replicated tensors for a broadcast: the knob is on and the run is one node."""
    return os.environ.get(READ_ONCE_ENV) == "1" and get_local_world_size() == dist.get_world_size()


def _common_entries(gathered: list[list[Entry] | None]) -> list[Entry]:
    """Empty unless every rank offers entries, then the ones every rank offers identically."""
    if any(offered is None for offered in gathered):
        return []
    return sorted(set.intersection(*(set(offered) for offered in gathered)))


def broadcast_replicated_once(
    offered: list[Entry] | None, read: Callable[[str], torch.Tensor], device
) -> dict[str, torch.Tensor]:
    """COLLECTIVE: ``{model key: tensor}`` for the entries every rank offers identically, each read once by global rank 0
    through ``read(model key)`` and broadcast; empty when the ranks agree on none, and the caller reads those per rank.
    ``offered`` None takes part in the agreement without offering, which empties the agreed set for all.

    A failing read on rank 0 raises only after every broadcast has been made, with zeros standing in for the tensors
    after it, so no peer waits in a collective its source skipped; the caller's closing fence rejects the load."""
    if not is_multi_rank_run():
        return {}
    entries = combine_across_ranks(offered, _common_entries, what="the replicated tensors to read once")
    failure: Exception | None = None
    shared: dict[str, torch.Tensor] = {}
    for model_key, shape, dtype in entries:
        tensor = None
        if dist.get_rank() == 0 and failure is None:
            try:
                tensor = read(model_key)
            except Exception as exc:
                failure = exc
        if tensor is None:
            tensor = torch.zeros(shape, dtype=DTYPES[dtype], device=device)
        nccl_safe_broadcast(tensor, src=0)
        shared[model_key] = tensor
    if failure is not None:
        raise failure
    if entries and dist.get_rank() == 0:
        logger.info(f"Read {len(entries)} replicated tensors once and broadcast them to {dist.get_world_size()} ranks")
    return shared
