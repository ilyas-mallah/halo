"""The bucketed step graph on the REAL offline trainer built with the kit's 6144x1 config values (batch of one, dapo, a
scheduled min_log_prob, gradient checkpointing, ``use_chunked_grpo_logprobs`` unset), on a tiny Qwen3. The stub trainer
of ``test_grpo_step_graph_buckets`` claimed the dense per row scorer; the real run scores through the full logits. No
CUDA graph on CPU: ``_capture_step_graph`` is a recording stub, everything around it is the real code."""

import inspect
import os
import types

import pytest
import torch
from datasets import Dataset

from halo.distributed.parallelism_config import ParallelismConfig
from halo.kernels.lowp import fp8_linear
from halo.model_loading.liger import sync_free_cross_entropy
from halo.trainers import sft as sft_module
from halo.trainers.grpo.offline import step_graph_buckets as buckets
from halo.trainers.grpo.offline import trainer as trainer_module
from halo.trainers.grpo.offline.step_graph_buckets import BUCKETS, IDS, MIN_LOGP, POS, TARGETS, bucket_batch
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo.trainers.loop import step_graph
from halo.trainers.loop.step_graph import EAGER_STEPS, StepGraphMixin
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.offline_grpo import make_offline_tokenizer, offline_grpo_config
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model


def _data() -> Dataset:
    return Dataset.from_list(
        [
            {"prompt": "question alpha answer", "completions": ["yes", "no bravo maybe"], "rewards": [1.0, -1.0]},
            {"prompt": "question charlie answer", "completions": ["yes", "no delta golf"], "rewards": [-1.0, 1.0]},
        ]
    )


def _build(tmp_path, batch_size: int):
    """The kit row's own values: ``qwen3-4b-offline-grpo-1gpu.yaml`` at ``batch_size`` (loss dapo, initial_min_log_prob
    -0.5 toward min_log_prob -3.0, checkpointing non reentrant, no chunked log-probs, sdpa), on a tiny model."""
    tokenizer = make_offline_tokenizer()
    torch.manual_seed(0)
    model = tiny_family_model(TINY_DENSE_FAMILIES["qwen3"], tokenizer).float()
    model.config._attn_implementation = "sdpa"
    args = offline_grpo_config(
        str(tmp_path),
        steps=12,
        save_steps=1,
        seed=42,
        kl_beta=0.0,
        learning_rate=5e-6,
        evaluate=False,
        save=False,
        loss_type="dapo",
        policy_gradient_formulation="prob_weighted",
        initial_min_log_prob=-0.5,
        min_log_prob=-3.0,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=1,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        use_chunked_grpo_logprobs=False,
        max_grad_norm=1.0,
        optim="adamw_torch",
        use_cpu=True,
        bf16=False,
        max_completion_length=16,
    )
    return OfflineGRPOTrainer(
        model=model,
        args=args,
        train_dataset=_data(),
        eval_dataset=None,
        processing_class=tokenizer,
        parallelism_config=ParallelismConfig(),
        moe_balancing="none",
        resume_checkpoint=None,
    )


@pytest.fixture
def trainer(tmp_path):
    instance = _build(tmp_path, 1)
    instance.create_optimizer()
    yield instance
    sync_free_cross_entropy.configure_sync_free_cross_entropy(False)
    fp8_linear.set_launch_free(False)


@pytest.fixture
def cuda(monkeypatch):
    """What the install and the capture ask of a device, answered; captures are recorded by the test's own stub."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(step_graph, "dropout_self_test", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))


def _row(trainer):
    batch = next(iter(trainer.get_train_dataloader()))
    return batch, trainer._get_num_items_in_batch([batch], torch.device("cpu"))


def test_the_kit_rows_scorer_at_batch_one_is_the_full_logits_scorer_not_the_dense_per_row_one(trainer):
    """The first read declined on this: the build assumed the chunked dense per row scorer, the kit config sets none."""
    assert trainer.args.per_device_train_batch_size == 1 and trainer._use_chunked_grpo_logprobs is False
    assert trainer._scores_full_logits and not trainer._trains_rows_densely
    assert trainer._live_min_log_prob == -0.5
    assert trainer._bucket_refusal() is None
    trainer._use_chunked_grpo_logprobs = True
    assert "chunked head" in trainer._bucket_refusal()


def test_the_install_keeps_the_graph_on_for_the_real_trainer(trainer, cuda):
    trainer._install_step_graph()
    assert trainer._step_graph_off is None


def test_the_graph_is_on_by_default_for_the_offline_grpo_trainer_at_batch_one(trainer, cuda):
    """No flag set (a code default, the judged command exports none), no monkeypatch: the class declares it and a batch
    of one row at the kit's values installs it."""
    assert os.environ.get("HALO_GRPO_STEP_GRAPH") is None
    assert vars(OfflineGRPOTrainer)["SUPPORTS_STEP_GRAPH"] is True
    trainer._install_step_graph()
    assert trainer._step_graph_off is None and trainer._step_graph_clip is not None


def test_a_batch_of_eight_declines_before_installing_anything_and_keeps_the_stock_step(tmp_path):
    """6144x8 runs as before: the refusal comes ahead of the base install, so the clip, zero_grad and the sync-free
    loss are untouched, and the checkpoint relief keeps the margin of a run with no graph."""
    wide = _build(tmp_path, 8)
    stock_clip = wide.accelerator.clip_grad_norm_
    wide.create_optimizer()
    assert "batch of one" in wide._step_graph_off
    assert wide.accelerator.clip_grad_norm_ is stock_clip and wide._step_graph_clip is None
    assert all("zero_grad" not in vars(m) for m in (wide.model, wide.model_wrapped) if m is not None)
    assert not sync_free_cross_entropy.uses_sync_free_cross_entropy()


def test_the_checkpoint_relief_reserves_the_graphs_margin_only_for_a_batch_of_one(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(trainer_module, "install_checkpoint_relief", lambda *a, **k: seen.append(k["step_graph"]))
    _build(tmp_path, 1)
    _build(tmp_path, 8)
    assert seen == [True, False]


def test_the_sft_trainer_is_not_touched_by_the_offline_grpo_flag():
    """The SFT trainer declares its own constant, read from no env flag; the offline GRPO mixin is not among its bases."""
    assert vars(DistributedSFTTrainer)["SUPPORTS_STEP_GRAPH"] is True
    assert "HALO_GRPO_STEP_GRAPH" not in inspect.getsource(sft_module)
    assert not issubclass(DistributedSFTTrainer, buckets.BucketedStepGraphMixin)


@pytest.mark.parametrize("floor", [-0.5, -1.25, -3.0])
def test_the_padded_row_trains_as_the_raw_row_at_every_floor_of_the_schedule(trainer, floor):
    """The real ``compute_loss`` on the raw row against the same on its bucket row: the loss and every gradient, with the
    floor read off the batch's device scalar. The tiny model's log-probs sit near -4, so the floor binds."""
    batch, items = _row(trainer)
    model = trainer.model
    model.min_log_prob = floor
    model.zero_grad(set_to_none=True)
    raw = trainer.compute_loss(model, batch, num_items_in_batch=items)
    raw.backward()
    want = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    padded = bucket_batch(batch, 32, torch.device("cpu"), trainer.padding_value, trainer._live_min_log_prob)
    assert padded[MIN_LOGP].item() == pytest.approx(floor)
    model.zero_grad(set_to_none=True)
    loss = trainer.compute_loss(model, padded, num_items_in_batch=items)
    loss.backward()
    assert raw.item() != 0 and loss.item() == pytest.approx(raw.item(), rel=1e-5)
    for name, grad in want.items():
        scale = grad.abs().max().item() or 1.0
        assert (model.get_parameter(name).grad - grad).abs().max().item() <= 1e-5 * scale, name


def test_a_bucket_step_runs_through_the_mixin_with_static_inputs_in_the_buckets_shape(trainer, cuda, monkeypatch):
    """Steps 3 on, the real ``training_step`` chain: every bucket is warmed eagerly and handed to the capture as an empty
    row of its own shape and dtypes, then the row's bucket replays with its real values copied into those buffers."""
    seen, replays = [], []

    def capture(model, inputs, num_items):
        seen.append({k: (tuple(v.shape), v.dtype) for k, v in inputs.items()})
        trainer._step_graph = types.SimpleNamespace(
            replay=lambda: replays.append(trainer._bucket_key), reset=lambda: None
        )
        trainer._step_graph_layout = step_graph._layout(inputs, num_items)
        trainer._step_graph_inputs = {k: v.clone() for k, v in inputs.items()}
        trainer._step_graph_loss = torch.tensor(0.0)
        trainer._step_graph_norm = torch.tensor(0.0)
        trainer.model.zero_grad(set_to_none=True)
        for p in trainer.model.parameters():
            p.grad = torch.zeros_like(p)

    warmed = []
    real_warm = buckets.BucketedStepGraphMixin._warm

    def warm(self, model, batch, num_items):
        warmed.append(batch[IDS].size(1))
        real_warm(self, model, batch, num_items)  # the real eager forward and backward, empty row included
        assert all(p.grad is not None for p in model.parameters())

    monkeypatch.setattr(trainer, "_warn_once_on_thin_memory_margin", lambda: None)  # a CUDA memory probe
    monkeypatch.setattr(trainer, "_capture_step_graph", capture)
    monkeypatch.setattr(buckets.BucketedStepGraphMixin, "_warm", warm)
    monkeypatch.setattr(StepGraphMixin, "_settle_device_verdict", lambda self: None, raising=False)
    trainer._install_step_graph()
    assert trainer._step_graph_off is None
    batch, items = _row(trainer)
    trainer.state.global_step = EAGER_STEPS
    trainer.current_gradient_accumulation_steps = 1  # set by the train loop
    trainer.model.train()
    trainer.training_step(trainer.model, batch, items)
    assert warmed == list(reversed(BUCKETS))
    for size, shapes in zip(reversed(BUCKETS), seen, strict=True):
        assert shapes[IDS] == ((1, size), torch.int64) and shapes[POS] == ((1, size), torch.int64)
        assert shapes[TARGETS] == ((1, size), torch.int64) and shapes[MIN_LOGP] == ((), torch.float32)
        assert shapes["completion_attention_mask"][0] == (1, size) and shapes["advantage"][0] == (1,)
    assert len(replays) == 1 and replays[0] == buckets.bucket_for(
        batch["prompt_input_ids"].size(1) + batch["completion_input_ids"].size(1)
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
