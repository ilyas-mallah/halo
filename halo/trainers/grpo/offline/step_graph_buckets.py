"""The offline GRPO step as one CUDA graph per row-length bucket, for a batch of one row scored through the full logits
(the kit row's scorer: ``use_chunked_grpo_logprobs`` unset, so the model's own forward and TRL's log-softmax). A row is
right-padded to the next bucket, which adds exact zeros to the loss and to every gradient. All buckets are warmed and
captured at the first graph step over empty rows, so no judged step captures."""

# A row's real length varies, so each row is right-padded to the next bucket: causal attention leaves every real
# position as it was, and the loss reads the completion mask alone. Each bucket keeps its own gradients, which a
# replay's optimizer step must find in ``p.grad``. The scheduled ``min_log_prob`` changes every step, so it travels as
# a device scalar of the batch, not as a constant of the capture.

import logging
from contextlib import contextmanager

import torch
import torch.nn.functional as F
from transformers import masking_utils
from trl.trainer.utils import selective_log_softmax

from halo.data.collators.offline_grpo import REF_PER_TOKEN_LOGPS_COLUMN
from halo.models.attention.selection import effective_attn_implementation
from halo.runtime.ranks import is_global_main_process
from halo.trainers.loop.step_graph import EAGER_STEPS, StepGraphMixin

logger = logging.getLogger(__name__)

# Padded row lengths. The kit's 8192 rows run 26 to 1,521 tokens (mean 475): these five pad the mean row by 1.28x.
BUCKETS = (256, 512, 768, 1024, 1536)
IDS, POS, TARGETS, MIN_LOGP = "bucket_ids", "bucket_pos", "bucket_targets", "bucket_min_log_prob"
_STATE = (
    "_step_graph",
    "_step_graph_layout",
    "_step_graph_inputs",
    "_step_graph_num_items",
    "_step_graph_loss",
    "_step_graph_norm",
    "_step_graph_records",
)


def bucket_for(length: int) -> int | None:
    """The smallest bucket holding ``length`` tokens, None past the largest."""
    return next((bucket for bucket in BUCKETS if length <= bucket), None)


def bucket_batch(
    inputs: dict, bucket: int, device: torch.device, pad_id: int, min_log_prob: float | None = None
) -> dict:
    """The one-row batch as ``bucket`` tokens: ``IDS`` is prompt, completion, then pads; ``POS`` is ``[1, bucket]``, the
    hidden positions that score the completion first and the rest after, a permutation of the row so the gather has no
    repeats; the completion tensors are zero padded, and a pad's mask is 0; ``MIN_LOGP`` is this step's floor as a device
    scalar (a fill kernel, no host copy). Only device ops, no host read."""
    prompt, completion = inputs["prompt_input_ids"].to(device), inputs["completion_input_ids"].to(device)
    if prompt.size(0) != 1:
        raise ValueError(f"a bucketed step is one row, not {prompt.size(0)}")
    start = prompt.size(1)

    def pad(tensor, value=0):
        return F.pad(tensor.to(device), (0, bucket - tensor.size(-1)), value=value)

    batch = {
        IDS: pad(torch.cat([prompt, completion], dim=1), pad_id),
        POS: ((torch.arange(bucket, device=device) + (start - 1)) % bucket).unsqueeze(0),
        TARGETS: pad(completion, pad_id),
        "completion_attention_mask": pad(inputs["completion_attention_mask"]),
        "advantage": inputs["advantage"].to(device),
        "group_size": inputs["group_size"].to(device),
    }
    if REF_PER_TOKEN_LOGPS_COLUMN in inputs:
        batch[REF_PER_TOKEN_LOGPS_COLUMN] = pad(inputs[REF_PER_TOKEN_LOGPS_COLUMN])
    if min_log_prob is not None:
        batch[MIN_LOGP] = torch.full((), min_log_prob, dtype=torch.float32, device=device)
    return batch


def resized(batch: dict, old: int, new: int) -> dict:
    """An empty batch of bucket ``new`` with ``batch``'s dtypes: what a capture needs, as it reads no values."""
    return {key: v.new_zeros(tuple(new if size == old else size for size in v.shape)) for key, v in batch.items()}


@contextmanager
def single_sequence_forward():
    """The bucket row is one sequence by construction, so transformers' packed-sequence probe, which reads a device flag
    back at the start of every forward (a sync a capture refuses), is skipped for the forward inside the block."""
    probe = masking_utils._preprocess_mask_arguments

    def preprocess(config, inputs_embeds, attention_mask, cache, position_ids, layer_idx, encoder_hidden_states=None):
        return probe(config, inputs_embeds, attention_mask, cache, None, layer_idx, encoder_hidden_states)

    masking_utils._preprocess_mask_arguments = preprocess
    try:
        yield
    finally:
        masking_utils._preprocess_mask_arguments = probe


def bucket_logps(model, batch: dict) -> torch.Tensor:
    """``[1, bucket]`` log-probs of the targets at the completion's hidden positions: the full-logits scorer's math (the
    model's own head over the kept positions, TRL's log-softmax) over a padded row; the entries past the completion are
    meaningless and masked by the loss."""
    with single_sequence_forward():
        logits = model(input_ids=batch[IDS], attention_mask=None, use_cache=False, logits_to_keep=batch[POS]).logits
    return selective_log_softmax(logits, batch[TARGETS])


class BucketedStepGraphMixin(StepGraphMixin):
    """Placed after ``DistributedTrainerMixin`` in the trainer's bases, so its token accounting sees the raw batch. The
    host provides ``padding_value``, ``beta``, ``_precompute_reference``, ``_scores_full_logits`` and
    ``_live_min_log_prob``."""

    _banked: dict[int, dict] = {}
    _bucket_key: int | None = None

    def _install_step_graph(self) -> None:
        """A run the buckets do not reproduce is refused before the base installs anything, so it keeps the stock clip,
        zero_grad and loss exactly as with the graph off."""
        if self.SUPPORTS_STEP_GRAPH and (reason := self._bucket_refusal()) is not None:
            self._step_graph_off = reason
            if is_global_main_process():
                logger.warning(f"Step graph off: {reason}")
            return
        super()._install_step_graph()

    def _bucket_refusal(self) -> str | None:
        """Why this run's step is not the padded dense per row step the buckets reproduce."""
        args = self.args
        if args.per_device_train_batch_size != 1:
            return "a bucketed step is a batch of one row"
        if not self._scores_full_logits:
            return "the rows are scored by the chunked head, and the buckets reproduce the full-logits scorer"
        if (attention := effective_attn_implementation(self.accelerator.unwrap_model(self.model).config)) != "sdpa":
            return f"attention is {attention}, and the padded row is shown neutral on sdpa"
        if self.beta != 0.0 and not self._precompute_reference:
            return "a live reference forward is not bucketed"
        return None

    def _step_graph_metric_sinks(self):
        return (self._sign_metrics["train"],)

    def training_step(self, model, inputs, num_items_in_batch=None):
        """The two eager steps run on the raw row. From then on the row is padded to its bucket and the step replays that
        bucket's graph; a row past the largest bucket, or a capture that fails, turns the graphs off for the run."""
        eager = EAGER_STEPS + getattr(self, "fp8_warmup_steps", 0)
        if self._step_graph_off is not None or self.state.global_step < eager:
            return super().training_step(model, inputs, num_items_in_batch)
        length = inputs["prompt_input_ids"].size(1) + inputs["completion_input_ids"].size(1)
        if (bucket := bucket_for(length)) is None:
            self._turn_step_graph_off(f"a row of {length} tokens is past the largest bucket, {BUCKETS[-1]}")
            return super().training_step(model, inputs, num_items_in_batch)
        batch = bucket_batch(inputs, bucket, self.accelerator.device, self.padding_value, self._live_min_log_prob)
        params = [p for p in model.parameters() if p.requires_grad]
        if not self._banked:
            self._capture_buckets(model, batch, bucket, params, num_items_in_batch)
            if self._step_graph_off is not None:
                return super().training_step(model, inputs, num_items_in_batch)
        self._use_bucket(bucket, params)
        return super().training_step(model, batch, num_items_in_batch)

    def _capture_buckets(self, model, batch, bucket, params, num_items_in_batch) -> None:
        """Every bucket's graph, the largest first so the smaller ones fit in what it leaves, each with its own
        gradients: the capture's backward allocates them from the graph's pool, and they stay as the bucket's ``p.grad``."""
        self._banked = {}
        for size in reversed(BUCKETS):
            self._use_bucket(size, params)
            empty = resized(batch, bucket, size)
            self._warm(model, empty, num_items_in_batch)
            self._capture_step_graph(model, empty, num_items_in_batch)
            if self._step_graph is None:
                return
            self._banked[size] = {name: getattr(self, name) for name in _STATE} | {"grads": [p.grad for p in params]}
        if is_global_main_process():
            logger.info(f"✓ Step graph: {len(BUCKETS)} bucket graphs captured, rows padded to {BUCKETS}")

    def _warm(self, model, batch, num_items_in_batch) -> None:
        """One eager forward and backward over the empty bucket row, so the kernels of its shape compile and load here and
        not inside the capture. Its gradients are dropped by the capture's own zero_grad, its metric records here."""
        sinks = self._step_graph_metric_sinks()
        held = [sink.take_records() for sink in sinks]
        super(StepGraphMixin, self).training_step(model, batch, num_items_in_batch)
        for sink, records in zip(sinks, held, strict=True):
            sink.take_records()
            sink.add_records(records)

    def _use_bucket(self, key: int, params: list) -> None:
        """Make the graph of bucket ``key`` (empty before its capture) the one the step runs, with its gradients."""
        if key == self._bucket_key:
            return
        state = self._banked.get(key) or dict.fromkeys(_STATE) | {"_step_graph_inputs": {}, "_step_graph_records": []}
        for name in _STATE:
            setattr(self, name, state[name])
        for p, grad in zip(params, state.get("grads") or [None] * len(params), strict=True):
            p.grad = grad
        self._bucket_key = key

    def _turn_step_graph_off(self, reason: str, graph=None) -> None:
        """Every bucket's graph and gradients go back to the driver, then the base turns the run eager."""
        banked, self._banked, self._bucket_key = self._banked, {}, None
        while banked:
            banked.popitem()[1]["_step_graph"].reset()
        super()._turn_step_graph_off(reason, graph)
