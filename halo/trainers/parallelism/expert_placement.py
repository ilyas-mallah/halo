"""The trainer side of expert placement: when the fit runs, whether the card can hold what it changes, and the move."""

from __future__ import annotations

import hashlib
import logging
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

from halo.distributed.expert_parallel.moe_layer.layer import (
    LayerFit,
    apply_expert_placement,
    drop_expert_placement_fit,
    fit_expert_placement,
    rank_loads,
)
from halo.distributed.expert_parallel.placement import (
    MemoryReading,
    block_totals,
    placement_memory_plan,
    placement_probe_enabled,
)
from halo.runtime.dtensor import to_local
from halo.runtime.ranks import get_global_rank, is_global_main_process

if TYPE_CHECKING:
    from halo.distributed.expert_parallel.config import EPConfig
    from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase

logger = logging.getLogger(__name__)

_GIB = 1024**3


def _digest(value: object) -> str:
    return hashlib.sha256(repr(value).encode()).hexdigest()[:16]


def _bytes(tensor: torch.Tensor) -> int:
    local = to_local(tensor)
    return local.numel() * local.element_size()


class ExpertPlacementMixin:
    """Fits a per layer expert placement once, at the optimizer boundary after ``warmup_placement_steps`` steps, and
    moves the experts only if every rank's plan admits it. Off unless ``HALO_EP_PLACEMENT_WARMUP`` is set."""

    _ep_placement_finalized = False
    _ep_placement_fit_at: int | None = None
    _ep_placement_tokens_seen = 0
    _ep_placement_plan: tuple[int, int, int] | None = None

    if TYPE_CHECKING:
        # Supplied by the trainer.
        args: Any
        model: torch.nn.Module

        def compute_loss(self, model: torch.nn.Module, inputs: Any) -> torch.Tensor: ...

        optimizer: Any
        state: Any
        FORWARD_ROWS_PER_EXAMPLE: int

        def _ep_layers(self) -> list[EPMoELayerBase]: ...

        @classmethod
        def declared_row_length(cls, training_config, *sources) -> int | None: ...

    def _advance_expert_placement(self, ep_config: EPConfig, inputs: Any) -> None:
        """Called at the head of every training step while the fit is open: counts the tokens a warm-up forward carries,
        and on the first step past the window fits and decides."""
        step = self.state.global_step
        if self._ep_placement_fit_at is None:
            self._ep_placement_fit_at = step + ep_config.warmup_placement_steps
        if step >= self._ep_placement_fit_at:
            self._ep_placement_finalized = True
            self._finish_expert_placement(ep_config, inputs)
            return
        tokens = inputs.get("input_ids") if hasattr(inputs, "get") else None
        if isinstance(tokens, torch.Tensor):
            self._ep_placement_tokens_seen = max(self._ep_placement_tokens_seen, tokens.numel())

    def _declared_forward_tokens(self) -> int:
        """What one forward may carry: the declared row length, padded as the collator pads it, times its rows. 0 when
        the run does not bound it."""
        width = self.declared_row_length(self.args) or 0
        alignment = getattr(self.args, "pad_to_multiple_of", None) or 1
        rows = (getattr(self.args, "per_device_train_batch_size", 0) or 0) * self.FORWARD_ROWS_PER_EXAMPLE
        return ((width + alignment - 1) // alignment) * alignment * rows

    def _expert_placement_reading(self, layers: list[EPMoELayerBase]) -> MemoryReading | None:
        """This rank's device memory now, or ``None`` off CUDA. ``static`` is what the rank holds whatever the batch:
        weights, gradients and optimizer state. ``exchange`` is four copies of the largest tensor the move sends."""
        if not torch.cuda.is_available():
            return None
        device = torch.cuda.current_device()
        total = torch.cuda.get_device_properties(device).total_memory
        free, _ = torch.cuda.mem_get_info(device)

        def state_bytes(param: torch.nn.Parameter) -> list[int]:
            held = self.optimizer.state.get(param, {}).values()
            return [_bytes(value) for value in held if isinstance(value, torch.Tensor) and value.ndim]

        params = list(self.model.parameters())
        static = 2 * sum(_bytes(param) for param in params) + sum(sum(state_bytes(param)) for param in params)
        banks = [
            size
            for layer in layers
            for _, param in layer.expert_named_params()
            for size in (_bytes(param), *state_bytes(param))
        ]
        return MemoryReading(
            total=total,
            peak_reserved=torch.cuda.max_memory_reserved(device),
            external=max(0, total - free - torch.cuda.memory_reserved(device)),
            static=static,
            exchange=4 * max(banks, default=0),
            tokens_seen=self._ep_placement_tokens_seen,
            tokens_declared=self._declared_forward_tokens(),
        )

    def _local_placement_verdict(
        self, ep_config: EPConfig, layers: list[EPMoELayerBase], fits: list[LayerFit]
    ) -> tuple[bool, str, int, int, str, str]:
        """``(admitted, why not, predicted bytes, limit bytes, state schema digest, table digest)`` for this rank.
        Rank local, never raises, so every rank still reaches the exchange of verdicts."""
        try:
            if not fits:
                return False, "no layer recorded any routing", 0, 0, "", ""
            if getattr(self, "_pp_runner", None) is not None:
                return False, "pipeline parallelism runs the steps", 0, 0, "", ""
            schema = []
            for fit in fits:
                _, layer_schema, blocker = fit.layer.expert_rows_to_move(self.optimizer)
                if blocker:
                    return False, f"{type(fit.layer).__name__}: {blocker}", 0, 0, "", ""
                schema.append(sorted(layer_schema.items(), key=repr))
            reading = self._expert_placement_reading(layers)
            if reading is None:
                return False, "no CUDA device to read memory from", 0, 0, "", ""
            stock, placed = rank_loads(fits)
            ok, predicted, limit, why = placement_memory_plan(reading, stock, placed)
            if ok:
                self._ep_placement_plan = (predicted, limit, reading.peak_reserved)
            return ok, why, predicted, limit, _digest(schema), _digest([fit.row for fit in fits])
        except Exception as error:  # a rank local failure must still join the exchange of verdicts
            return False, f"{type(error).__name__}: {error}", 0, 0, "", ""

    def _probe_loss(self, inputs: Any) -> float:
        """COLLECTIVE: the mean over ranks of the loss of ``inputs`` through the model as it stands, no gradient."""
        with torch.no_grad():
            loss = self.compute_loss(self.model, inputs).detach().float().reshape(())
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(loss)
            loss = loss / dist.get_world_size()
        return loss.item()

    def _finish_expert_placement(self, ep_config: EPConfig, inputs: Any = None) -> None:
        """COLLECTIVE over every rank, before any expert row moves: fit, plan, agree, then move or stay contiguous."""
        layers = self._ep_layers()
        fits = fit_expert_placement(layers)
        verdict = self._local_placement_verdict(ep_config, layers, fits)
        verdicts = [verdict]
        if dist.is_available() and dist.is_initialized():
            verdicts = [None] * dist.get_world_size()
            dist.all_gather_object(verdicts, verdict)
        refusals = [(rank, v[1]) for rank, v in enumerate(verdicts) if not v[0]]
        if not refusals and len({v[4] for v in verdicts}) > 1:
            refusals = [(0, "ranks hold different expert optimizer state")]
        if not refusals and len({v[5] for v in verdicts}) > 1:
            refusals = [(0, "ranks fitted different tables")]
        ep_config.warmup_placement_steps = 0
        if refusals:
            rank, why = refusals[0]
            drop_expert_placement_fit(layers)
            self._ep_placement_plan = None
            if is_global_main_process():
                predicted, limit = max((v[2], v[3]) for v in verdicts)
                logger.warning(
                    f"Expert placement refused, experts stay in the contiguous layout: rank {rank}: {why} "
                    f"({len(refusals)} of {len(verdicts)} ranks refused; highest predicted device peak "
                    f"{predicted / _GIB:.2f} GiB against a limit of {limit / _GIB:.2f} GiB)."
                )
            return
        probing = placement_probe_enabled() and inputs is not None
        before = self._probe_loss(inputs) if probing else None
        apply_expert_placement(fits, self.optimizer)
        drop_expert_placement_fit(layers)
        after = self._probe_loss(inputs) if probing else None
        if probing and is_global_main_process():
            logger.info(
                f"Expert placement probe on step {self.state.global_step}'s batch: loss {before:.6f} before the move, "
                f"{after:.6f} after, relative difference {abs(after - before) / abs(before):.2e}."
            )
        if is_global_main_process():
            stock, placed = self._placement_imbalance(fits)
            logger.info(
                f"Expert placement engaged on {len(fits)} layers at step {self.state.global_step}: mean over layers of "
                f"busiest rank load over mean {stock:.3f} contiguous, {placed:.3f} placed (the fit's own routing). "
                f"Predicted device peak {max(v[2] for v in verdicts) / _GIB:.2f} GiB, limit "
                f"{max(v[3] for v in verdicts) / _GIB:.2f} GiB."
            )

    @staticmethod
    def _placement_imbalance(fits: list[LayerFit]) -> tuple[float, float]:
        """Mean over the fitted layers of the busiest rank's load over the mean rank's: contiguous, then placed."""

        def busiest_over_mean(fit: LayerFit, row: range | tuple[int, ...]) -> float:
            totals = block_totals(row, fit.counts, fit.layer.ep_size)
            return max(totals) / (sum(totals) / len(totals))

        stock = [busiest_over_mean(fit, range(len(fit.counts))) for fit in fits]
        placed = [busiest_over_mean(fit, fit.row) for fit in fits]
        return sum(stock) / len(fits), sum(placed) / len(fits)

    def _log_expert_placement_peak(self) -> None:
        """After the first placed optimizer step: the plan's prediction beside what this rank then measured, so the next
        calibration reads both off one line per rank."""
        if self._ep_placement_plan is None or not torch.cuda.is_available():
            return
        predicted, limit, warm_reserved = self._ep_placement_plan
        self._ep_placement_plan = None
        logger.info(
            "RANK %d: expert placement (bytes): predicted device peak=%d, limit=%d, "
            "warm-up reserved=%d, after the first placed step allocated=%d, reserved=%d",
            get_global_rank(),
            predicted,
            limit,
            warm_reserved,
            torch.cuda.max_memory_allocated(),
            torch.cuda.max_memory_reserved(),
        )
