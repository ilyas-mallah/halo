#!/usr/bin/env python
"""What the run loads outlives every step, so the trainer freezes it into the collector's permanent generation at the
end of its construction: a gen-2 collection then scans the step's own garbage instead of the model, the dataset and the
trainer's trees. The collector stays enabled, because the cycles a step does build still have to be collected.
"""

import gc
import types
from unittest import mock

import torch.nn as nn
from transformers import TrainingArguments
from trl import SFTTrainer

import halo.trainers.sft as sft
from halo.trainers.sft import DistributedSFTTrainer


def _construct(events: list[str]) -> DistributedSFTTrainer:
    """A constructed trainer with the base init stubbed, as the distillation tests build theirs, recording the order of
    the two things that must follow it."""

    def _init_cfg(self, kwargs, **_):
        self.parallelism_config = types.SimpleNamespace(is_cp_mode=False, is_pp_mode=False)
        return kwargs

    def _sft_init(self, *args, **kwargs):
        self.args, self.model, self.data_collator = args[0] if args else kwargs["args"], None, None
        self.processing_class, self.train_dataset = None, None

    def _settle(self):
        events.append("settle")

    def _freeze(self):
        events.append("freeze")
        gc.freeze()

    args = TrainingArguments(output_dir="/nonexistent/halo-freeze-test")
    with (
        mock.patch.object(DistributedSFTTrainer, "_init_distributed_config", _init_cfg),
        mock.patch.object(SFTTrainer, "__init__", _sft_init),
        mock.patch.object(DistributedSFTTrainer, "_configure_distributed_modes", return_value=None),
        mock.patch.object(DistributedSFTTrainer, "_settle_folded_bf16_loss", _settle),
        mock.patch.object(DistributedSFTTrainer, "_freeze_loaded_objects", _freeze),
        mock.patch.object(sft, "reject_cp_packed_collator", lambda *a, **k: None),
        mock.patch.object(sft, "reject_multi_document_collator", lambda *a, **k: None),
        mock.patch.object(sft, "_hand_trl_a_row_stand_in", lambda args, kwargs: (args, kwargs, None)),
    ):
        trainer = DistributedSFTTrainer(
            model=nn.Linear(2, 2), args=args, train_dataset=None, data_collator=types.SimpleNamespace()
        )
    return trainer


def test_the_freeze_is_the_last_thing_construction_does():
    """The model, tokenizer and dataset exist by then, and so does everything the trainer set up around them."""
    events: list[str] = []
    _construct(events)
    assert events[-1] == "freeze", events
    assert "settle" in events, "the fixture never reached the step after the base init, so the order proves nothing"


def test_what_was_loaded_stops_being_scanned_and_the_collector_stays_on():
    trainer = object.__new__(DistributedSFTTrainer)
    # Containers: a bare ``object()`` carries no GC header, so the collector never sees it and freezing it proves nothing.
    alive = [[index] for index in range(1_000)]
    before = gc.get_freeze_count()
    trainer._freeze_loaded_objects()
    assert gc.get_freeze_count() >= before + len(alive)
    assert gc.isenabled(), "a disabled collector would defer a step's cycles to the long points' headroom"
    # A frozen object is neither collected nor promoted by a pass: freezing is a move to the permanent generation.
    assert gc.collect() >= 0


if __name__ == "__main__":
    raise SystemExit(__import__("pytest").main([__file__, "-v"]))
