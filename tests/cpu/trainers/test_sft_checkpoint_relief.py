#!/usr/bin/env python
"""The keep plan on a checkpointed SFT run: a dense LoRA adapter saves what a full run's layer saves, so the refusal that
protected the byte estimate no longer stops it; the SFT trainer installs the relief only where checkpointing is on; and
the margin it takes on a step that may replay as a CUDA graph keeps that graph's capture guard satisfiable."""

import types
from unittest import mock

import pytest
import torch
from peft import LoraConfig, get_peft_model
from torch import nn
from transformers import Qwen3Config, Qwen3ForCausalLM, TrainingArguments
from trl import SFTTrainer

import halo.trainers.sft as sft
from halo.trainers.grpo.offline.checkpoint_relief import (
    MARGIN_BYTES,
    CheckpointRelief,
    LayerGeometry,
    head_bytes_per_token,
    layer_bytes_per_token,
    relief_refusal,
    step_graph_margin_bytes,
    unchecked_count,
)
from halo.trainers.loop.step_graph import PEAK_SHARE
from halo.trainers.sft import DistributedSFTTrainer

GIB = 2**30
# Qwen3-4B-Instruct-2507 on one H200: 36 dense layers of hidden 2560, q 4096, kv 1024, intermediate 9728, vocab 151936.
QWEN3_4B = LayerGeometry(hidden=2560, q_width=4096, kv_width=1024, intermediate=9728, vocab=151936, num_layers=36)
# The row recipe's adapter targets, over every projection of a dense layer.
ROW_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
OUTPUT_DIR = "/nonexistent/halo-sft-relief-test"


def _dense_model() -> Qwen3ForCausalLM:
    config = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
    )
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(config).float()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    return model


def _lora_model() -> nn.Module:
    """The row's adapter: r64, alpha 128, on all seven projections of a dense Qwen3."""
    adapter = LoraConfig(r=64, lora_alpha=128, lora_dropout=0.0, target_modules=ROW_TARGETS)
    return get_peft_model(_dense_model(), adapter)


def _args(**overrides) -> types.SimpleNamespace:
    values = {"gradient_checkpointing": True, "gradient_checkpointing_kwargs": {"use_reentrant": False}}
    return types.SimpleNamespace(**{**values, **overrides})


def test_the_rows_dense_adapter_gets_the_keep_plan(monkeypatch):
    """The refusal protected the estimate, which a dense adapter does not change: every linear still saves its input."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    model = _lora_model()
    assert relief_refusal(_args(), model, peft=True) is None
    assert relief_refusal(_args(), model) is None


class _Quantized(nn.Module):
    """A module of a package whose wrappers quantize the weights they hold."""


_Quantized.__module__ = "bitsandbytes.nn.modules"


def test_a_quantized_adapter_is_still_refused(monkeypatch):
    """A wrapper that holds the base weights in a low precision saves a set the estimate does not count."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    model = _lora_model()
    model.config.quantization_config = {"quant_method": "bitsandbytes", "load_in_4bit": True}
    assert "bitsandbytes" in relief_refusal(_args(), model, peft=True)
    model.config.quantization_config = None
    model.add_module("quantized", _Quantized())
    assert "bitsandbytes" in relief_refusal(_args(), model, peft=True)


def test_the_s2_margin_never_leaves_the_card_past_the_step_graphs_guard():
    """The relief spends at most ``available - margin``, so a step starting on an empty card peaks at ``total - margin``,
    and the graph captures only under ``PEAK_SHARE`` of the card: the margin has to hold the rest of that share."""
    total = 140 * GIB
    margin = step_graph_margin_bytes(total)
    assert margin == MARGIN_BYTES + int((1 - PEAK_SHARE) * total)
    assert total - margin <= PEAK_SHARE * total
    assert total - MARGIN_BYTES > PEAK_SHARE * total, "the stock margin alone leaves the card past that guard"


def test_the_16384_by_1_point_keeps_twelve_layers_where_the_stock_margin_would_cost_the_graph():
    """131 GiB free at the forward and 1.3 GiB of adapter gradients and moments still to allocate: the S2 margin keeps
    12 of the 36 layers and lands the eager peak under the guard, where the stock margin's 21 land it past it."""
    input_bytes = 16_384 * 2_560 * 2
    layer = layer_bytes_per_token(QWEN3_4B, 2) * 16_384
    head = head_bytes_per_token(QWEN3_4B, 2) * 16_384
    pending = int(1.3 * GIB)

    def kept(margin: int) -> int:
        return unchecked_count(
            QWEN3_4B,
            itemsize=2,
            input_bytes=input_bytes,
            available_bytes=131 * GIB,
            pending_bytes=pending,
            margin_bytes=margin,
        )

    def peak_gib(count: int) -> float:
        """What the card holds at the step's peak: the 9 GiB it held before, and the decision's own spend."""
        spent = pending + count * layer + (36 - count) * input_bytes + head
        return (140 * GIB - 131 * GIB + spent) / GIB

    s2 = kept(step_graph_margin_bytes(140 * GIB))
    assert s2 == 12 and peak_gib(s2) <= PEAK_SHARE * 140
    assert kept(MARGIN_BYTES) == 21 and peak_gib(kept(MARGIN_BYTES)) > PEAK_SHARE * 140


def _trainer(model: nn.Module, args: TrainingArguments) -> DistributedSFTTrainer:
    """A constructed trainer with the base init stubbed, as the freeze test builds one: the model and args handed to
    the relief are the ones the run built."""

    def _init_cfg(self, kwargs, **_):
        self.parallelism_config = types.SimpleNamespace(is_cp_mode=False, is_pp_mode=False)
        return kwargs

    def _sft_init(self, *ctor_args, **kwargs):
        self.args, self.model = ctor_args[0] if ctor_args else kwargs["args"], kwargs["model"]

    with (
        mock.patch.object(DistributedSFTTrainer, "_init_distributed_config", _init_cfg),
        mock.patch.object(SFTTrainer, "__init__", _sft_init),
        mock.patch.object(DistributedSFTTrainer, "_configure_distributed_modes", return_value=None),
        mock.patch.object(DistributedSFTTrainer, "_settle_folded_bf16_loss", return_value=None),
        mock.patch.object(DistributedSFTTrainer, "_install_supervised_capacity", return_value=None),
        mock.patch.object(DistributedSFTTrainer, "_freeze_loaded_objects", return_value=None),
        mock.patch.object(sft, "reject_cp_packed_collator", lambda *a, **k: None),
        mock.patch.object(sft, "reject_multi_document_collator", lambda *a, **k: None),
        mock.patch.object(sft, "_hand_trl_a_row_stand_in", lambda args, kwargs: (args, kwargs, None)),
    ):
        return DistributedSFTTrainer(model=model, args=args, train_dataset=None, data_collator=types.SimpleNamespace())


def _pretend_h200(monkeypatch) -> None:
    """The card the row runs on, as the relief reads it: the guard, the device and its 140 GiB."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda *a, **k: types.SimpleNamespace(total_memory=140 * GIB)
    )


def test_a_checkpointed_sft_run_installs_the_relief_with_the_s2_margin(monkeypatch):
    # Built before the CUDA patch, which would send TrainingArguments looking for the device it says exists.
    args = TrainingArguments(
        output_dir=OUTPUT_DIR, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    _pretend_h200(monkeypatch)
    trainer = _trainer(_lora_model(), args)
    assert isinstance(trainer._checkpoint_relief, CheckpointRelief)
    assert trainer._checkpoint_relief.margin_bytes == step_graph_margin_bytes(140 * GIB)
    assert len(trainer._checkpoint_relief.layers) == 2
    trainer._checkpoint_relief.close()


def test_a_run_without_checkpointing_installs_nothing(monkeypatch):
    """The main SFT row runs ``gradient_checkpointing: false``, so the relief has no recompute to relax there."""
    args = TrainingArguments(output_dir=OUTPUT_DIR, gradient_checkpointing=False)
    _pretend_h200(monkeypatch)
    trainer = _trainer(_lora_model(), args)
    assert trainer._checkpoint_relief is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
