import pytest
import torch
from torch import nn
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.configs.sft import SFTScriptArguments
from halo.kernels.lowp.fp8_linear import FP8Linear
from halo.model_loading.fp8_decoder import install_qwen3_fp8_linears


@pytest.mark.parametrize(
    ("group", "attention", "mlp"), [("all", True, True), ("attention", True, False), ("mlp", False, True)]
)
def test_fp8_decoder_only_converts_requested_middle_block_projections(group, attention, mlp):
    config = Qwen3Config(hidden_size=32, intermediate_size=64, num_hidden_layers=4, vocab_size=128)
    model = Qwen3ForCausalLM(config).to(torch.bfloat16)
    params = dict(model.named_parameters())
    count = install_qwen3_fp8_linears(model, group, fp8_backward=True)

    assert count == 2 * (4 * attention + 3 * mlp)
    assert type(model.lm_head) is nn.Linear
    assert type(model.model.embed_tokens) is nn.Embedding
    assert type(model.model.norm) is type(model.model.layers[0].input_layernorm)
    for index, layer in enumerate(model.model.layers):
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            assert type(getattr(layer.self_attn, name)) is (FP8Linear if attention and index in (1, 2) else nn.Linear)
        for name in ("gate_proj", "up_proj", "down_proj"):
            assert type(getattr(layer.mlp, name)) is (FP8Linear if mlp and index in (1, 2) else nn.Linear)
    assert set(dict(model.named_parameters())) == set(params)
    assert all(value is params[name] and value.dtype == torch.bfloat16 for name, value in model.named_parameters())


def test_sft_fp8_is_disabled_by_default():
    assert SFTScriptArguments.__dataclass_fields__["sft_fp8_linears"].default == "off"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
