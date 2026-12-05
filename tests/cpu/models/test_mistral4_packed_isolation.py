#!/usr/bin/env python
"""Packed-document isolation on Mistral4. A flash backend isolates a packed row's documents only when
``Mistral4Attention`` hands ``position_ids`` to the attention interface; flash kernels cannot run on CPU, so a spy
checks the interface's inputs."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import transformers.models.mistral4.modeling_mistral4 as m4
from transformers import Mistral4Config
from transformers.models.mistral4.modeling_mistral4 import ALL_ATTENTION_FUNCTIONS, Mistral4ForCausalLM

from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.families.mistral4 import EPMistral4MoELayer, install_mistral4_split_checkpoint
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.optimizers.compact_expert_grad import compact_expert_gradient
from halo.trainers.parallelism.grad_clipping import GradientClippingMixin, local_grad_norm_sq

SEED = 1234


def _tiny_model() -> Mistral4ForCausalLM:
    torch.manual_seed(SEED)
    config = Mistral4Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        kv_lora_rank=32,
        q_lora_rank=None,
        qk_nope_head_dim=16,
        qk_rope_head_dim=8,
        v_head_dim=16,
        num_local_experts=4,
        num_experts_per_tok=2,
        max_position_embeddings=512,
    )
    return Mistral4ForCausalLM(config).eval()


def _packed_inputs(doc_lens: tuple[int, ...], vocab: int = 128, seed: int = 7):
    """One flattened row with per-document position_ids, the collator's shape."""
    g = torch.Generator().manual_seed(seed)
    input_ids = torch.randint(4, vocab, (1, sum(doc_lens)), generator=g)
    position_ids = torch.cat([torch.arange(n) for n in doc_lens]).unsqueeze(0)
    return input_ids, position_ids


class _SpyInterface:
    """Records the ``position_ids`` each call saw, then answers with the module's own eager."""

    def __init__(self):
        self.position_ids: list[torch.Tensor | None] = []

    def __call__(self, module, query, key, value, attention_mask, **kwargs):
        self.position_ids.append(kwargs.pop("position_ids", None))
        return m4.eager_attention_forward(module, query, key, value, attention_mask, **kwargs)


def test_flash_interface_receives_position_ids():
    model = _tiny_model()
    input_ids, position_ids = _packed_inputs((5, 4, 3))

    spy = _SpyInterface()
    ALL_ATTENTION_FUNCTIONS.register("flash_spy", spy)
    model.config._attn_implementation = "flash_spy"
    model(input_ids=input_ids, position_ids=position_ids, use_cache=False)
    received = spy.position_ids
    assert len(received) == model.config.num_hidden_layers and all(
        seen is not None and torch.equal(seen, position_ids) for seen in received
    ), (
        "Mistral4Attention dropped position_ids before the flash interface — packed documents attend across each "
        "other on every shipped mistral4 recipe (FA2 + packing)"
    )


def test_dense_path_isolates_documents():
    """Doc A precedes doc B, so causality already hides B from A; a broken packed mask lets B attend back into A.
    Pins the masking_utils packed-mask route Mistral4 relies on for dense backends."""
    model = _tiny_model()
    lens = (6, 5)
    input_ids, position_ids = _packed_inputs(lens)
    variant = input_ids.clone()
    variant[0, : lens[0]] = (variant[0, : lens[0]] + 17) % 128

    model.config._attn_implementation = "sdpa"
    with torch.no_grad():
        base = model(input_ids=input_ids, position_ids=position_ids, use_cache=False).logits
        swapped = model(input_ids=variant, position_ids=position_ids, use_cache=False).logits

    # Doc A's tokens change each expert's grouped-GEMM batch composition, which reorders fp32 reductions for doc B
    # (~1e-7). A mask leak reads ~1e-1.
    drift = (base[0, lens[0] :] - swapped[0, lens[0] :]).abs().max().item()
    assert drift < 1e-6, f"doc B's logits moved {drift:.2e} when doc A changed — dense packed mask broken"


def _ep_model(dtype, *, fp32_experts=False):
    model = _tiny_model().train().to(dtype)
    ep = EPConfig(
        1,
        stage_world_size=1,
        nvlink_domain_size=1,
        experts_fsdp_managed=False,
        use_grouped_gemm=False,
        fp32_experts=fp32_experts,
    )
    ep.finalize_expert_assignment(model.config.num_local_experts)
    for layer in model.model.layers:
        mlp = layer.mlp
        assert isinstance(mlp, torch.nn.Module)
        wrapped = EPMistral4MoELayer(mlp, ep)
        layer.add_module("mlp", wrapped)
        wrapped._use_grouped_mm = True
        wrapped._expert_kernels_warmed = True
    return model


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    ("budget", "attention_replays", "gate_replays"), [(1, True, True), (50_000, False, True), (2**17, False, False)]
)
def test_split_checkpoint_matches_full_layer(dtype, budget, attention_replays, gate_replays):
    model = _ep_model(dtype)
    layers = model.model.layers
    attn = layers[0].self_attn
    assert isinstance(attn, torch.nn.Module)

    kwargs = {"use_reentrant": True}
    input_ids, position_ids = _packed_inputs((5, 4, 3))

    def run():
        model.zero_grad(set_to_none=True)
        enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs=kwargs)
        with (
            patch.object(attn, "forward", wraps=attn.forward) as attention,
            patch.object(torch.nn.functional, "grouped_mm", wraps=torch.nn.functional.grouped_mm) as gemm,
        ):
            logits = model(input_ids=input_ids, position_ids=position_ids, use_cache=False).logits
            logits.float().square().mean().backward()
        grads = {name: param.grad.clone() for name, param in model.named_parameters() if param.grad is not None}
        return logits, grads, attention.call_count, gemm.call_count

    base_logits, base_grads, base_attention_calls, base_gemm_calls = run()
    install_mistral4_split_checkpoint(model, budget * dtype.itemsize // 4 or 1)
    logits, grads, attention_calls, gemm_calls = run()

    torch.testing.assert_close(logits, base_logits, rtol=0, atol=0)
    torch.testing.assert_close(grads, base_grads, rtol=0, atol=0)
    assert attention_calls == base_attention_calls - int(not attention_replays)
    assert gemm_calls == base_gemm_calls - (0 if gate_replays else len(layers))


@pytest.mark.parametrize("split", [False, True])
def test_compact_expert_gradients_keep_the_clipped_adamw_step(monkeypatch, split):
    monkeypatch.setenv("HALO_BF16_REMAINDER_MASTER", "0")  # the compact path is for fp32 masters

    class Clip(GradientClippingMixin):
        _device_mesh = None
        _fsdp_wrapped = False
        _pp_chain_group = None
        _ep_config = SimpleNamespace(stage_world_size=8, expert_tp_size=1, dispatch_ep_group=None)

        def __init__(self, optimizer, experts):
            self.optimizer = optimizer
            self.experts = experts

        def _get_sharded_expert_param_ids(self):
            return {id(p) for p in self.experts}

        def _tp_sharded_plain_param_ids(self):
            return set()

        def clip(self, model):
            def sync(_):
                for p in self.experts:
                    if p.grad is not None:
                        p.grad.div_(8)

            return self._global_norm_clip("Expert-parallel", sync, defer_to_optimizer=True)(model, 1.0)

    def setup(compact):
        model = _ep_model(torch.bfloat16, fp32_experts=True)
        if split and compact:
            install_mistral4_split_checkpoint(model, 2**17)
        enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
        experts = []
        for layer in model.model.layers:
            wrapped = layer.mlp
            assert isinstance(wrapped, EPMistral4MoELayer)
            experts.extend(p for _, p in wrapped.expert_named_params())
        optimizer = AdamWBF16(model.named_parameters(), lr=5e-6, weight_decay=0)
        if compact:
            optimizer.store_compact_expert_gradients(experts, 8)
        return model, experts, optimizer, Clip(optimizer, experts)

    base, base_experts, base_optimizer, base_clip = setup(False)
    compact, compact_experts, compact_optimizer, compact_clip = setup(True)
    input_ids, position_ids = _packed_inputs((5, 4, 3))

    for _ in range(2):
        for model in (base, compact):
            logits = model(input_ids=input_ids, position_ids=position_ids, use_cache=False).logits
            (128 * logits.float().square().mean()).backward()
        for p, q in zip(base_experts, compact_experts, strict=True):
            stored = compact_expert_gradient(q)
            assert stored is not None and stored.grad is not None
            assert q.grad is None and stored.grad.dtype == torch.bfloat16
            torch.testing.assert_close(p.grad, stored.grad.float(), rtol=0, atol=0)
        torch.testing.assert_close(compact_clip.clip(compact), base_clip.clip(base), rtol=1e-6, atol=0)
        for optimizer in (base_optimizer, compact_optimizer):
            optimizer.step()
            optimizer.zero_grad()
        for p, q in zip(base_experts, compact_experts, strict=True):
            torch.testing.assert_close(p, q, rtol=0, atol=0)
            for key in ("exp_avg", "exp_avg_sq"):
                torch.testing.assert_close(
                    base_optimizer.state[p][key], compact_optimizer.state[q][key], rtol=0, atol=0
                )


def test_compact_norm_divides_before_squaring():
    raw = torch.full((2,), 2e19, dtype=torch.bfloat16)
    expected = local_grad_norm_sq([raw.float().div_(8)], device="cpu")
    assert expected.isfinite()
    torch.testing.assert_close(local_grad_norm_sq([raw], device="cpu", divisor=8), expected, rtol=0, atol=0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
