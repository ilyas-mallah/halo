"""An in process arm schedule: one launch walks blocks of steps, each under one arm, and times every step per arm.
``HALO_ARM_SCHEDULE=<first>:<block>:<arm>,...`` (off unless set); an arm is ``off`` or ``+`` joined ``o4``, ``o7``,
``shared``, ``nopad`` (W27 off), ``nomulti`` (O1 off), ``wire<N>``. ``HALO_ARM_TRACE=wait,warmup,active,repeat,ranks`` adds a profiler window whose steps the medians skip,
and ``HALO_ARM_TRACE_STACK=<ranks>`` gives those ranks' window python stacks (the host timeline).
Each rank writes ``arms-rank<N>.json`` to ``HALO_ARM_OUT``."""

from __future__ import annotations

import json
import logging
import os
import time
from collections import defaultdict
from pathlib import Path
from statistics import median

import torch
import torch.distributed as dist
from torch.profiler import ProfilerAction, schedule
from transformers import TrainerCallback

from halo.callbacks.rank_ledger import ledger_callbacks
from halo.callbacks.torch_profiler import TorchProfilerCallback
from halo.diagnostics.profiling import should_profile_this_rank
from halo.distributed.expert_parallel.deepep import backends as deepep_backends
from halo.distributed.expert_parallel.moe_layer import layer as moe_layer
from halo.distributed.expert_parallel.moe_layer import wire_pipeline
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.optimizers import adamw_bf16
from halo.trainers.parallelism.grad_clipping import FUSED_EXPERT_DIVIDE_ENV

logger = logging.getLogger(__name__)

SCHEDULE_ENV, OUT_ENV, TRACE_ENV = "HALO_ARM_SCHEDULE", "HALO_ARM_OUT", "HALO_ARM_TRACE"
TRACE_STACK_ENV = "HALO_ARM_TRACE_STACK"


def parse_schedule(text: str) -> tuple[int, int, list[str]]:
    first, block, arms = text.split(":")
    return int(first), int(block), arms.split(",")


def parse_arm(name: str) -> dict:
    """The switch state of one arm; a switch the arm does not name is off."""
    state = {"o4": False, "o7": False, "shared": False, "nopad": False, "nomulti": False, "wire": 1}
    for part in [] if name == "off" else name.split("+"):
        if part in ("o4", "o7", "shared", "nopad", "nomulti"):
            state[part] = True
        elif part.startswith("wire") and part[4:].isdigit():
            state["wire"] = int(part[4:])
        else:
            raise ValueError(f"unknown arm switch {part!r} in {name!r}")
    return state


def set_bank_overlap(model, optimizer, on: bool) -> bool:
    """Move the expert banks' optimizer step on or off the side stream. False where the optimizer has no overlap."""
    optimizer = getattr(optimizer, "optimizer", optimizer)
    if not hasattr(optimizer, "overlap_updates"):
        return False
    if not on:
        optimizer.stop_overlap()
        return True
    readers = [
        (layer, banks)
        for _, layer in named_ep_layers(model)
        if not layer.ep_config.experts_fsdp_managed
        and (banks := [p for _, p in layer.expert_named_params() if p is not None and p.is_cuda])
    ]
    if readers:
        optimizer.overlap_updates(readers)
    return bool(readers)


def apply_arm(state: dict, model=None, optimizer=None) -> dict:
    """Set the arm's switches in this process; the returned dict says which took effect."""
    wire_pipeline.WIRE_CHUNKS = state["wire"]
    moe_layer._SHARED_OVERLAP_ENABLED = state["shared"]
    deepep_backends.PAD_ONCE = not state["nopad"]
    adamw_bf16.MULTI_TENSOR_LAUNCH = not state["nomulti"]
    # O7 is read from the environment at every step's expert divide.
    if state["o7"]:
        os.environ[FUSED_EXPERT_DIVIDE_ENV] = "1"
    else:
        os.environ.pop(FUSED_EXPERT_DIVIDE_ENV, None)
    return {"o4": set_bank_overlap(model, optimizer, state["o4"]) if model is not None else False}


class ArmSchedule(TrainerCallback):
    def __init__(self, spec: str, out_dir: str | None = None, profiled=None):
        self.first, self.block, self.arms = parse_schedule(spec)
        self.states = {name: parse_arm(name) for name in self.arms}
        self.out_dir = out_dir
        self.profiled = profiled or (lambda step: False)
        self.cuda = torch.cuda.is_available()
        self.rows: list[tuple] = []
        self.applied: dict[str, dict] = {}
        self._arm, self._lead, self._start = "start", False, None
        self._written = 0
        self._path = None

    def _now(self):
        if not self.cuda:
            return time.perf_counter()
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return event

    def _rank(self) -> int:
        return dist.get_rank() if dist.is_available() and dist.is_initialized() else 0

    def _flush(self, final: bool = False) -> None:
        """Append one json line per finished step to ``arms-rank<N>.jsonl``, so a killed launch keeps its earlier arms.
        A step whose end event is still in flight waits for the next call."""
        if not self.out_dir:
            return
        if self._path is None:
            Path(self.out_dir).mkdir(parents=True, exist_ok=True)
            self._path = Path(self.out_dir, f"arms-rank{self._rank()}.jsonl")
        lines = []
        while self._written < len(self.rows):
            step, arm, a, b, profiled, lead = self.rows[self._written]
            if self.cuda and not (final or b.query()):
                break
            ms = a.elapsed_time(b) if self.cuda else (b - a) * 1e3
            lines.append(json.dumps([step, arm, round(ms, 3), profiled, lead]))
            self._written += 1
        if lines:
            with self._path.open("a") as handle:
                handle.write(chr(10).join(lines) + chr(10))

    def on_step_begin(self, args, state, control, model=None, optimizer=None, **kwargs):
        step = state.global_step
        self._flush()
        self._lead = step >= self.first and (step - self.first) % self.block == 0
        if self._lead:
            self._arm = self.arms[((step - self.first) // self.block) % len(self.arms)]
            if dist.is_available() and dist.is_initialized():
                dist.barrier()
            self.applied[self._arm] = apply_arm(self.states[self._arm], model, optimizer)
            logger.info("[arms] step %d arm %s %s", step, self._arm, self.applied[self._arm])
        self._start = self._now()

    def on_step_end(self, args, state, control, **kwargs):
        step = state.global_step - 1
        self.rows.append((step, self._arm, self._start, self._now(), self.profiled(step), self._lead))

    def on_train_end(self, args, state, control, **kwargs):
        if self.cuda:
            torch.cuda.synchronize()
        self._flush(final=True)
        steps = [
            (s, arm, a.elapsed_time(b) if self.cuda else (b - a) * 1e3, p, lead) for s, arm, a, b, p, lead in self.rows
        ]
        summary = summarize(steps) | {"applied": self.applied}
        rank = self._rank()
        if self.out_dir:
            Path(self.out_dir).mkdir(parents=True, exist_ok=True)
            Path(self.out_dir, f"arms-rank{rank}.json").write_text(json.dumps(summary))
        if rank == 0:
            logger.info("[arms] %s", json.dumps({k: v for k, v in summary.items() if k != "steps"}))


def summarize(steps: list[tuple[int, str, float, bool, bool]]) -> dict:
    """Per arm: the median step time over the steps that are neither a block's first (the switch) nor profiled."""
    per_arm = defaultdict(list)
    for _, arm, ms, profiled, lead in steps:
        if arm != "start" and not profiled and not lead:
            per_arm[arm].append(ms)
    return {
        "median_ms": {arm: round(median(values), 3) for arm, values in per_arm.items()},
        "n": {arm: len(values) for arm, values in per_arm.items()},
        "steps": [[s, arm, round(ms, 3), p, lead] for s, arm, ms, p, lead in steps],
    }


def arm_callbacks(output_dir: str | None = None) -> list[TrainerCallback]:
    """The schedule and, with ``HALO_ARM_TRACE``, its profiler window, and with ``HALO_ARM_LEDGER`` the rank ledger; empty
    when none is asked for."""
    spec = os.environ.get(SCHEDULE_ENV)
    ledger = ledger_callbacks(os.environ.get(OUT_ENV))
    if not spec:
        return ledger
    callbacks: list[TrainerCallback] = []
    profiled = None
    if trace := os.environ.get(TRACE_ENV):
        wait, warmup, active, repeat, ranks = trace.split(",", 4)
        plan = schedule(wait=int(wait), warmup=int(warmup), active=int(active), repeat=int(repeat))
        profiled = lambda step: plan(step) != ProfilerAction.NONE  # noqa: E731
        callbacks.append(
            TorchProfilerCallback(
                output_dir,
                wait=int(wait),
                warmup=int(warmup),
                active=int(active),
                repeat=int(repeat),
                ranks=ranks,
                record_shapes=False,
                profile_memory=False,
                with_stack=bool(stack := os.environ.get(TRACE_STACK_ENV)) and should_profile_this_rank(stack),
                export_memory_timeline=False,
            )
        )
    return [ArmSchedule(spec, os.environ.get(OUT_ENV), profiled), *callbacks, *ledger]
