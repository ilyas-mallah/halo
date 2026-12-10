"""Budget gate of Mistral4's retained activations. A layer keeps its attention and gate-up activations only while the
bytes that retention needs, counted from the shapes, fit in the device memory the full-checkpoint step left free, less
a safety margin. A step that does not fit takes the full checkpoint, with one log line, and never fails."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

import torch

from halo.env import env_non_negative_int

logger = logging.getLogger(__name__)

GIB = 2**30
DEFAULT_MARGIN_BYTES = 8 * GIB
# The budget in MiB of ``HALO_MISTRAL_SPLIT_CHECKPOINT_MIB`` when it is unset (job 2 and the stack job ran 24576); 0 is off.
DEFAULT_SPLIT_CHECKPOINT_MIB = 24576


def split_checkpoint_budget_mib() -> int:
    """``HALO_MISTRAL_SPLIT_CHECKPOINT_MIB``: the retained activations' budget in MiB, 24576 unset, 0 off."""
    return env_non_negative_int("HALO_MISTRAL_SPLIT_CHECKPOINT_MIB", DEFAULT_SPLIT_CHECKPOINT_MIB)


# The balanced row count of a rank over what its busiest step received on the head's first run (29.7 k over 24.6 k).
GATE_UP_ROW_SKEW = 1.25
# Optimizer state exists from the second step on, and a step's peak holds it only then.
WARMUP_STEPS = 2


@dataclass(frozen=True)
class DeviceMemory:
    """The allocator's and the driver's readings the gate plans with, in bytes."""

    free: int
    total: int
    reserved: int
    peak_reserved: int


def cuda_memory(device: torch.device) -> DeviceMemory:
    free, total = torch.cuda.mem_get_info(device)
    return DeviceMemory(free, total, torch.cuda.memory_reserved(device), torch.cuda.max_memory_reserved(device))


def gate_up_bytes(rows: int, width: int, itemsize: int) -> int:
    """One layer's retained gate-up projection output: ``rows`` expert rows of ``width`` columns."""
    return rows * width * itemsize


def estimated_expert_rows(tokens: int, top_k: int, ep_size: int, experts_per_rank: int, num_experts: int) -> int:
    """Rows this rank's experts receive in a balanced step, times :data:`GATE_UP_ROW_SKEW`."""
    return int(tokens * top_k * ep_size * experts_per_rank / num_experts * GATE_UP_ROW_SKEW)


def headroom_bytes(memory: DeviceMemory, baseline_peak_reserved: int) -> int:
    """Device bytes the full-checkpoint step left unused at its peak: the device total, less what lives outside the
    allocator (CUDA context, communication buffers) and less the allocator's own reserved peak."""
    outside_allocator = (memory.total - memory.free) - memory.reserved
    return memory.total - outside_allocator - baseline_peak_reserved


def layers_that_fit(per_layer_bytes: int, layer_count: int, headroom: int, margin: int) -> int:
    """How many layers retain: as many as fit in the headroom less the margin."""
    room = headroom - margin
    if room <= 0 or per_layer_bytes <= 0:
        return 0
    return min(layer_count, room // per_layer_bytes)


class RetentionGate:
    """Plans, once per training forward, which layers retain. The LAST ``k`` layers retain: their activations are freed
    first in backward, while the first layers' would stay live until gradients peak at its end.

    A step is planned from the peak the allocator reached on a full-checkpoint step of the same token count, so the
    first steps (warm-up, and any new token count) run the full checkpoint and measure. ``observe_backward_end`` reads
    that peak after backward, which is not destructive: the efficiency callback owns the peak counter's reset."""

    def __init__(
        self,
        layer_count: int,
        *,
        margin_bytes: int = DEFAULT_MARGIN_BYTES,
        warmup_steps: int = WARMUP_STEPS,
        memory: Callable[[torch.device], DeviceMemory | None] | None = None,
    ):
        self.layer_count = layer_count
        self.margin_bytes = margin_bytes
        self.warmup_steps = warmup_steps
        self._memory = memory or (lambda device: cuda_memory(device) if device.type == "cuda" else None)
        self.step = 0
        self.retained_layers = 0
        self.per_layer_bytes = 0
        self._tokens = 0
        self._device: torch.device | None = None
        self._baseline_peaks: dict[int, int] = {}
        self._logged: tuple | None = None

    def begin_forward(self, per_layer_bytes: int, tokens: int, device: torch.device) -> int:
        """Plan the layers of one training forward from the shapes; returns how many retain."""
        self.step += 1
        self._tokens, self._device = tokens, device
        self.per_layer_bytes = per_layer_bytes
        memory = self._memory(device)
        if memory is None:
            # No device allocator to read (CPU): the layers' own byte budget alone bounds retention.
            k, reason = self.layer_count, "no device memory reading"
        elif self.step <= self.warmup_steps or tokens not in self._baseline_peaks:
            k, reason = 0, "no full-checkpoint peak of this size yet"
        else:
            baseline = self._baseline_peaks[tokens]
            headroom = headroom_bytes(memory, baseline)
            k = layers_that_fit(per_layer_bytes, self.layer_count, headroom, self.margin_bytes)
            reason = (
                f"need {per_layer_bytes * self.layer_count / GIB:.2f} GiB, headroom {headroom / GIB:.2f} GiB, "
                f"margin {self.margin_bytes / GIB:.2f} GiB, baseline peak {baseline / GIB:.2f} GiB"
            )
        self.retained_layers = k
        self._log(k, reason)
        return k

    def retains(self, layer_index: int) -> bool:
        return layer_index >= self.layer_count - self.retained_layers

    def observe_backward_end(self) -> None:
        """Record the peak of a full-checkpoint step: the baseline retention must fit beside."""
        device = self._device
        if device is None or self.retained_layers or self.step < self.warmup_steps:
            return
        memory = self._memory(device)
        if memory is not None:
            self._baseline_peaks[self._tokens] = max(self._baseline_peaks.get(self._tokens, 0), memory.peak_reserved)

    def _log(self, k: int, reason: str) -> None:
        key = (k, reason if k == 0 else None)
        if key == self._logged:
            return
        self._logged = key
        if k == self.layer_count:
            logger.info(f"Mistral4 retention gate: all {k} layers retain ({reason})")
        elif k:
            logger.info(f"Mistral4 retention gate: the last {k} of {self.layer_count} layers retain ({reason})")
        else:
            logger.info(f"Mistral4 retention gate: full checkpoint ({reason})")
