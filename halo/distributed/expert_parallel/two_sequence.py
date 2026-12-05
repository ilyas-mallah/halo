"""W21, the two sequence pipeline of a Nemotron-H backbone: one micro batch of rows runs as two halves whose layers
interleave on two streams, each half dispatching through its own DeepEP buffer, so one half's wire runs under the other's
compute. Off unless ``HALO_W21`` is set. A call the plan cannot split runs the single batch forward and says why once."""

from __future__ import annotations

import contextlib
import functools
import logging
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.distributed.fsdp import FSDPModule
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHModel

from halo.distributed.expert_parallel.deepep.capacity import ARENA_HEADROOM
from halo.distributed.expert_parallel.deepep.lanes import lane_scope
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.env import env_flag
from halo.log import warn_once
from halo.models.families.nemotron_h import forward_row_groups
from halo.runtime.consensus import rank_min
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

TWO_SEQUENCE_ENV = "HALO_W21"
LANES = 2
# Free device memory the second lane's buffer needs beyond its own size, for the allocator pool its stream grows.
POOL_MARGIN = 1.25

_held = False
_warned: set = set()
# Calls by outcome ("applied" or the refusal text), so a run and a test can read what the plan decided.
outcomes: dict[str, int] = {}
_streams: dict[tuple[int, int], torch.cuda.Stream] = {}


def two_sequence_enabled() -> bool:
    return env_flag(TWO_SEQUENCE_ENV)


def hold_two_sequence() -> None:
    """Run single batch forwards until :func:`release_two_sequence`: the checkpointing plan measures one step."""
    global _held
    _held = True


def release_two_sequence() -> None:
    global _held
    _held = False


def split_rows(rows: int) -> tuple[int, int]:
    """The larger half first: the first MoE layer sizes the shared DeepEP capacity from the first half it dispatches."""
    first = math.ceil(rows / 2)
    return first, rows - first


def lane_buffer_bytes(tokens: int, ep_size: int, wire_width: int, top_k: int) -> int:
    """A lane's elastic buffer: ``ep_size * tokens * (2 * wire + 4 * top_k)`` at the arena's headroom
    (``deepep/backends.py`` ``_ElasticArena``)."""
    return int(ep_size * tokens * (2 * wire_width + 4 * top_k) * ARENA_HEADROOM)


def two_sequence_reserve_bytes(model: nn.Module, token_bound: int) -> int:
    """What the second lane's buffer holds beyond the step the checkpointing plan measures (lane 0 reuses the buffer that
    step built), for the plan to leave out of its budget. 0 when the switch is off or the model has no EP layer."""
    layers = named_ep_layers(model)
    if not two_sequence_enabled() or not layers or layers[0][1].ep_size <= 1:
        return 0
    layer = layers[0][1]
    # The second lane's buffer takes the capacity of the first, the larger half.
    return lane_buffer_bytes(-(-token_bound // 2), layer.ep_size, layer.dispatcher.wire_width, layer.top_k)


@dataclass(frozen=True)
class TwoSequencePlan:
    rows: tuple[int, int]
    lane_bytes: int


def two_sequence_refusals(
    *,
    rows: int,
    ep_size: int,
    legacy_backend: bool,
    training: bool,
    extras: tuple[str, ...] = (),
    free_bytes: int | None = None,
    lane_bytes: int = 0,
) -> list[str]:
    """Why a forward of ``rows`` sequences cannot run as two halves; empty when it can. From shape, the topology and the
    memory the second lane's buffer needs, never from which benchmark row is running."""
    reasons = []
    if _held:
        reasons.append("held while the checkpointing plan measures a step")
    if rows < 2:
        reasons.append(f"{rows} sequence in the micro batch: nothing to cut into halves")
    if ep_size <= 1:
        reasons.append("ep_size 1: no all-to-all to hide")
    if legacy_backend:
        reasons.append("the legacy DeepEP buffer is one pipeline per group and cannot serve two lanes")
    if not training:
        reasons.append("not a training forward with gradients")
    reasons.extend(extras)
    if free_bytes is not None and lane_bytes * POOL_MARGIN > free_bytes:
        reasons.append(
            f"the second lane's buffer needs {lane_bytes * POOL_MARGIN / 2**30:.2f} GiB and "
            f"{free_bytes / 2**30:.2f} GiB of the device is free"
        )
    return reasons


def _lane_stream(device: torch.device, lane: int) -> torch.cuda.Stream:
    key = (device.index if device.index is not None else torch.cuda.current_device(), lane)
    if key not in _streams:
        _streams[key] = torch.cuda.Stream(device=key[0])
    return _streams[key]


class LaneSchedule:
    """The lanes of one forward: on CUDA each owns a stream, which waits on the stream the forward started on and is
    waited on at the end, with the FSDP unit of a layer gathered once on the starting stream before both halves use it."""

    def __init__(self, device: torch.device):
        self._cuda = device.type == "cuda"
        self._streams = [_lane_stream(device, lane) for lane in range(LANES)] if self._cuda else []

    def _join_base(self) -> None:
        base = torch.cuda.current_stream()
        for stream in self._streams:
            stream.wait_stream(base)

    def begin(self, hidden: list[torch.Tensor]) -> list[torch.Tensor]:
        if self._cuda:
            self._join_base()
            for stream, part in zip(self._streams, hidden, strict=True):
                part.record_stream(stream)
        return list(hidden)

    def prepare_layer(self, layer: nn.Module) -> None:
        if isinstance(layer, FSDPModule):
            layer.unshard()
        if self._cuda:
            self._join_base()

    @contextlib.contextmanager
    def lane(self, index: int):
        with lane_scope(index):
            if self._cuda:
                with torch.cuda.stream(self._streams[index]):
                    yield
            else:
                yield

    def end(self, hidden: list[torch.Tensor]) -> list[torch.Tensor]:
        if self._cuda:
            base = torch.cuda.current_stream()
            for stream in self._streams:
                base.wait_stream(stream)
            for part in hidden:
                part.record_stream(base)
        return hidden


def _call_extras(input_ids, position_ids, attention_mask, cache, use_cache, kwargs) -> tuple[str, ...]:
    extras = []
    if input_ids is None:
        extras.append("the call passes inputs_embeds, not input_ids")
    if cache is not None or use_cache:
        extras.append("the call asks for a cache")
    if tensors := sorted(name for name, value in kwargs.items() if isinstance(value, torch.Tensor)):
        extras.append(f"the call passes tensors {tensors}, which are not cut by row")
    if isinstance(attention_mask, dict):
        extras.append("the attention masks arrive prebuilt")
    if position_ids is not None and position_ids.shape[0] != 1:
        extras.append("position_ids differ by row")
    return tuple(extras)


def _plan_call(backbone: nn.Module, input_ids, extras: tuple[str, ...]) -> tuple[TwoSequencePlan | None, list[str]]:
    """The plan for one forward, agreed by every rank: one collective, on every forward of an installed backbone."""
    layers = named_ep_layers(backbone)
    rows = 0 if input_ids is None else input_ids.shape[0]
    layer = layers[0][1] if layers else None
    first, second = split_rows(rows)
    lane_bytes = 0
    if layer is not None and input_ids is not None:
        lane_bytes = lane_buffer_bytes(
            first * input_ids.shape[1], layer.ep_size, layer.dispatcher.wire_width, layer.top_k
        )
    free = torch.cuda.mem_get_info()[0] if input_ids is not None and input_ids.is_cuda else None
    memory_ok = free is None or lane_bytes * POOL_MARGIN <= free
    lowest, negated_highest, all_fit = rank_min([rows, -rows, int(memory_ok)])
    reasons = two_sequence_refusals(
        rows=lowest,
        ep_size=0 if layer is None else layer.ep_size,
        legacy_backend=layer is not None and layer.ep_config.ep_buffer_backend == "legacy",
        training=backbone.training and torch.is_grad_enabled(),
        extras=extras if layer is not None else (*extras, "the backbone has no EP layer"),
    )
    if lowest != -negated_highest:
        reasons.append(f"ranks hold between {lowest} and {-negated_highest} sequences")
    if not all_fit:
        reasons.append(f"a rank lacks the {lane_bytes * POOL_MARGIN / 2**30:.2f} GiB the second lane's buffer needs")
    return (None if reasons else TwoSequencePlan((first, second), lane_bytes)), reasons


def _two_sequence_forward(backbone: NemotronHModel, original, **call):
    input_ids, attention_mask, position_ids = (
        call.get("input_ids"),
        call.get("attention_mask"),
        call.get("position_ids"),
    )
    extras = _call_extras(
        input_ids, position_ids, attention_mask, call.get("cache"), call.get("use_cache"), call.get("kwargs", {})
    )
    plan, reasons = _plan_call(backbone, input_ids, extras)
    if plan is None:
        key = "; ".join(reasons)
        outcomes[key] = outcomes.get(key, 0) + 1
        if is_global_main_process():
            warn_once(logger, _warned, key, "HALO_W21 is on but this forward runs as one batch: %s.", key)
        return original(**{k: v for k, v in call.items() if k != "kwargs"}, **call.get("kwargs", {}))
    outcomes["applied"] = outcomes.get("applied", 0) + 1
    if is_global_main_process():
        warn_once(logger, _warned, ("applied", plan.rows), "HALO_W21 on: rows cut %d + %d.", *plan.rows)
    return forward_row_groups(
        backbone,
        plan.rows,
        LaneSchedule(input_ids.device),
        input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        layer_kwargs=call.get("kwargs"),
    )


def install_two_sequence(model: nn.Module) -> int:
    """Wrap the forward of every Nemotron-H backbone in ``model`` with the two sequence plan; returns how many. Idempotent."""
    wrapped = 0
    for module in model.modules():
        if not isinstance(module, NemotronHModel) or getattr(module, "_two_sequence_installed", False):
            continue
        original = module.forward

        @functools.wraps(original)
        def forward(
            input_ids=None,
            inputs_embeds=None,
            position_ids=None,
            cache=None,
            use_cache=None,
            attention_mask=None,
            _backbone=module,
            _original=original,
            **kwargs,
        ):
            call = {
                "input_ids": input_ids,
                "inputs_embeds": inputs_embeds,
                "position_ids": position_ids,
                "cache": cache,
                "use_cache": use_cache,
                "attention_mask": attention_mask,
                "kwargs": kwargs,
            }
            return _two_sequence_forward(_backbone, _original, **call)

        module.forward = forward
        module._two_sequence_installed = True
        wrapped += 1
    return wrapped
