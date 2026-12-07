"""Python's collector out of the step loop: a pause on one rank mid-forward holds every peer at its next collective."""

import gc
import os

from transformers import TrainerCallback


class StepGarbageCollection(TrainerCallback):
    """Freezes what the run has built, stops the automatic collector, and collects the young generations at the end of
    every optimizer step, where the ranks have just met in the gradient norm (torchtitan's ``GarbageCollection``,
    Megatron's ``--manual-gc``). Only unreachable Python cycles are freed, never a tensor a step still holds. A forked
    loader worker starts with the collector on."""

    def on_train_begin(self, args, state, control, **kwargs):
        gc.collect()
        gc.freeze()
        gc.disable()
        os.register_at_fork(after_in_child=gc.enable)

    def on_step_end(self, args, state, control, **kwargs):
        gc.collect(1)

    def on_train_end(self, args, state, control, **kwargs):
        gc.enable()
