"""A tiny Qwen3 trained for a few steps through ``DistributedSFTTrainer`` on CPU, with the SFT row's levers armed or not,
for tests that hold a step's shape against the stock step's."""

import contextlib
import random
from dataclasses import dataclass

import torch
from datasets import Dataset
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer
from trl import SFTConfig

from halo.distributed.parallelism_config import ParallelismConfig
from halo.model_loading.fp8_decoder import install_fp8_linears
from halo.models.families.qwen3 import _PATCHED_MARKER, apply_qwen3_patches
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.sft_collator import build_sft_collator
from tests.common.tiny_models import word_level_tokenizer

SEED = 0
VOCAB = 256
# Token ids clear of the tokenizer's special ids.
TOKEN_RANGE = (10, VOCAB - 6)
STEPS = 3


@dataclass
class StepRecord:
    """What a run of steps left behind: each logged step's loss and gradient norm, why the step graph stayed off, how
    many projections were retyped for FP8, and the weights."""

    losses: list[float]
    grad_norms: list[float]
    step_graph_off: str | None
    fp8_projections: int
    weights: dict[str, torch.Tensor]


@contextlib.contextmanager
def stock_decoder_layer():
    """The decoder layer as transformers ships it, whatever an earlier test patched into the class."""
    patched = Qwen3DecoderLayer.__dict__.get("forward")
    saved_marker = Qwen3DecoderLayer.__dict__.get(_PATCHED_MARKER)
    yield
    Qwen3DecoderLayer.forward = patched
    if saved_marker is None and _PATCHED_MARKER in Qwen3DecoderLayer.__dict__:
        delattr(Qwen3DecoderLayer, _PATCHED_MARKER)


def tiny_qwen3_config(max_length: int) -> Qwen3Config:
    return Qwen3Config(
        vocab_size=VOCAB,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=max(max_length, 64),
        rms_norm_eps=1e-6,
        tie_word_embeddings=True,
    )


def run_steps(row_lengths: list[int], batch_size: int, *, stack: bool, output_dir: str) -> StepRecord:
    """Train one step per ``batch_size`` rows of the given lengths on the real SFT trainer, a stock decoder when
    ``stack`` is false and the SFT row's armed levers (the fused add and norm, FP8 projections selected as the script's
    default selects them) when true. Rows within a batch must share a length, as the reference rows' do."""
    assert len(row_lengths) % batch_size == 0
    config = tiny_qwen3_config(max(row_lengths))
    rng = random.Random(SEED)
    rows = Dataset.from_list(
        [{"input_ids": [rng.randrange(*TOKEN_RANGE) for _ in range(length)]} for length in row_lengths]
    )
    with stock_decoder_layer():
        if stack:
            apply_qwen3_patches()
        torch.manual_seed(SEED)
        model = Qwen3ForCausalLM(config).to(torch.bfloat16)
        fp8_projections = install_fp8_linears(model, "auto", fp8_backward=True) if stack else 0
        tokenizer = word_level_tokenizer([f"w{index}" for index in range(VOCAB - 6)])
        parallelism = ParallelismConfig()
        args = SFTConfig(
            output_dir=output_dir,
            max_steps=len(row_lengths) // batch_size,
            per_device_train_batch_size=batch_size,
            learning_rate=1e-3,
            lr_scheduler_type="constant",
            max_length=max(row_lengths),
            bf16=True,
            use_cpu=True,
            max_grad_norm=1.0,
            logging_steps=1,
            save_strategy="no",
            report_to=[],
            seed=SEED,
            data_seed=SEED,
            dataset_kwargs={"skip_prepare_dataset": True},
            remove_unused_columns=False,
            optim="adamw_torch_fused",
        )
        trainer = DistributedSFTTrainer(
            model=model,
            args=args,
            train_dataset=rows,
            processing_class=tokenizer,
            data_collator=build_sft_collator(tokenizer, args, config, parallelism),
            parallelism_config=parallelism,
        )
        trainer.train()
    history = [entry for entry in trainer.state.log_history if "loss" in entry and "grad_norm" in entry]
    return StepRecord(
        losses=[float(entry["loss"]) for entry in history],
        grad_norms=[float(entry["grad_norm"]) for entry in history],
        step_graph_off=trainer._step_graph_off,
        fp8_projections=fp8_projections,
        weights={name: tensor.detach().float().clone() for name, tensor in trainer.model.named_parameters()},
    )
