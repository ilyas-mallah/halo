"""The eight rank arrival ledger (``HALO_ARM_LEDGER=1``, off unless set). Every EP layer's dispatch, expert compute and
combine span is bracketed by two CUDA events, recorded with no sync. A leg ends at the same instant on every rank, so a
rank's span length is its wait for the slowest one: the rank with the shortest dispatch or combine is the laggard, and
the longest expert compute is the busiest rank. Step ``s`` is read at step ``s + 2`` and all-gathered as one small
tensor behind the queued work; the host reads the gathers once, at train end, into ``span-ledger.json`` beside the
arm output. A span is summed over its entries in a step, the recompute's replays included."""

from __future__ import annotations

import json
import logging
import os
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.distributed as dist
from transformers import TrainerCallback

from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers

logger = logging.getLogger(__name__)

LEDGER_ENV = "HALO_ARM_LEDGER"
SPANS = ("ep.dispatch", "ep.expert_compute", "ep.combine")
LAG_STEPS = 2


class SpanLedger(TrainerCallback):
    def __init__(self, out_dir: str | None = None):
        self.out_dir = out_dir
        self._steps: list[list | None] = []
        self._next = 0
        self._layers = 0
        self._gathered: list[torch.Tensor] = []

    def _span(self, layer: int):
        @contextmanager
        def span(label: str):
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            try:
                with torch.profiler.record_function(label):
                    yield
            finally:
                end.record()
                self._steps[-1].append((layer, label, start, end))

        return span

    def _gather(self, step: int) -> None:
        """This rank's ``[layers, spans]`` milliseconds of one finished step, all-gathered into ``[ranks, layers, spans]``."""
        cuda = torch.cuda.is_available()
        ms = torch.zeros(self._layers, len(SPANS), pin_memory=cuda)
        for layer, label, start, end in self._steps[step]:
            end.synchronize()
            ms[layer, SPANS.index(label)] += start.elapsed_time(end)
        self._steps[step] = None
        local = ms.to("cuda" if cuda else "cpu", non_blocking=True)
        out = [torch.empty_like(local) for _ in range(dist.get_world_size() if dist.is_initialized() else 1)]
        if len(out) > 1:
            dist.all_gather(out, local)
        else:
            out[0].copy_(local)
        self._gathered.append(torch.stack(out))

    def on_step_begin(self, args, state, control, model=None, **kwargs):
        if not self._layers:
            layers = named_ep_layers(model)
            self._layers = len(layers)
            for index, (_, layer) in enumerate(layers):
                layer._perf = self._span(index)
        while self._next <= len(self._steps) - LAG_STEPS:
            self._gather(self._next)
            self._next += 1
        self._steps.append([])

    def on_train_end(self, args, state, control, **kwargs):
        while self._next < len(self._steps):
            self._gather(self._next)
            self._next += 1
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        rank = dist.get_rank() if dist.is_initialized() else 0
        if rank != 0 or not self._gathered:
            return
        report = summarize(torch.stack([t.cpu() for t in self._gathered]))
        if self.out_dir:
            Path(self.out_dir).mkdir(parents=True, exist_ok=True)
            Path(self.out_dir, "span-ledger.json").write_text(json.dumps(report))
        logger.info("[ledger] %s", json.dumps(report["layers"]))


def summarize(steps: torch.Tensor) -> dict:
    """``steps`` is ``[steps, ranks, layers, spans]`` milliseconds. Per layer and span, the median over steps of the
    spread between the longest and shortest rank, and the rank that is shortest (``ep.dispatch``, ``ep.combine``: the
    laggard) or longest (``ep.expert_compute``: the busiest) most often, and every step's raw ``[ranks][layers][spans]``
    so the arm rows can split them by arm."""
    spread = (steps.amax(1) - steps.amin(1)).median(0).values
    shortest, longest = steps.argmin(1), steps.argmax(1)
    layers = []
    for layer in range(steps.shape[2]):
        row = {}
        for index, label in enumerate(SPANS):
            ranks = (longest if label == "ep.expert_compute" else shortest)[:, layer, index]
            row[label] = {"spread_ms": round(float(spread[layer, index]), 3), "rank": int(ranks.mode().values)}
        layers.append(row)
    per_step = [[[[round(v, 3) for v in layer] for layer in rank] for rank in step] for step in steps.tolist()]
    return {"steps": int(steps.shape[0]), "ranks": int(steps.shape[1]), "layers": layers, "per_step_ms": per_step}


def ledger_callbacks(out_dir: str | None) -> list[TrainerCallback]:
    return [SpanLedger(out_dir)] if os.environ.get(LEDGER_ENV) else []
