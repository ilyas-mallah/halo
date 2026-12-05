import pytest
import torch
from torch import nn
from transformers import MistralConfig, MistralForCausalLM, Qwen3Config, Qwen3ForCausalLM

from halo.configs.sft import SFTScriptArguments
from halo.kernels.lowp.fp8_linear import FP8Linear, FP8WeightGradLinear, outlier_channels
from halo.model_loading.fp8_decoder import (
    fp8_capability_reason,
    fp8_decline_reasons,
    install_fp8_linears,
    install_fp8_tied_head,
)
from halo.model_loading.liger.dispatch import LIGER_APPLIED_CONFIG_ATTR


@pytest.mark.parametrize(
    ("group", "attention", "mlp"),
    [("auto", True, True), ("all", True, True), ("attention", True, False), ("mlp", False, True)],
)
def test_fp8_decoder_only_converts_requested_middle_block_projections(group, attention, mlp):
    config = Qwen3Config(hidden_size=32, intermediate_size=64, num_hidden_layers=4, vocab_size=128)
    model = Qwen3ForCausalLM(config).to(torch.bfloat16)
    params = dict(model.named_parameters())
    count = install_fp8_linears(model, group, fp8_backward=True)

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


def test_another_dense_decoder_converts_by_its_projection_classes():
    """The family is decided by the block's classes, not by its config's model_type: any dense decoder converts."""
    config = MistralConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=3, vocab_size=128)
    model = MistralForCausalLM(config).to(torch.bfloat16)
    assert config.model_type != "qwen3"
    assert install_fp8_linears(model, "mlp", fp8_backward=False) == 3
    assert type(model.model.layers[1].mlp.gate_proj) is FP8Linear
    assert type(model.model.layers[1].self_attn.q_proj) is nn.Linear


def test_boundary_blocks_follow_the_projection_group():
    config = Qwen3Config(hidden_size=32, intermediate_size=64, num_hidden_layers=3, vocab_size=128)
    model = Qwen3ForCausalLM(config).to(torch.bfloat16)
    assert install_fp8_linears(model, "mlp", fp8_backward=True, include_boundary_blocks=True) == 9
    for layer in model.model.layers:
        assert type(layer.mlp.down_proj) is FP8Linear
        assert type(layer.self_attn.q_proj) is nn.Linear


def test_a_decoder_without_the_projection_names_says_which_is_missing():
    config = Qwen3Config(hidden_size=32, intermediate_size=64, num_hidden_layers=3, vocab_size=128)
    model = Qwen3ForCausalLM(config).to(torch.bfloat16)
    model.model.layers[1].mlp.down_proj = nn.Linear(64, 32, bias=True, dtype=torch.bfloat16)
    assert install_fp8_linears(model, "auto", fp8_backward=False) == 0
    assert type(model.model.layers[1].self_attn.q_proj) is nn.Linear
    with pytest.raises(TypeError, match="mlp.down_proj"):
        install_fp8_linears(model, "mlp", fp8_backward=False)


def test_sft_fp8_selects_compatible_decoders_by_default():
    assert SFTScriptArguments.__dataclass_fields__["sft_fp8_linears"].default == "auto"


def test_kv_can_be_selected_without_the_other_projections():
    config = Qwen3Config(hidden_size=32, intermediate_size=64, num_hidden_layers=3, vocab_size=128)
    model = Qwen3ForCausalLM(config).to(torch.bfloat16)
    assert install_fp8_linears(model, "off", fp8_backward=True, include_kv=True) == 2
    attention = model.model.layers[1].self_attn
    assert type(attention.k_proj) is FP8Linear and attention.k_proj.use_kv_cost
    assert type(attention.v_proj) is FP8Linear and attention.v_proj.use_kv_cost
    assert type(attention.q_proj) is nn.Linear


@pytest.mark.parametrize(("weight_grad_only", "expected_type"), [(False, FP8Linear), (True, FP8WeightGradLinear)])
def test_tied_head_remains_one_parameter_and_runs_on_the_model_loss_path(weight_grad_only, expected_type):
    config = Qwen3Config(
        hidden_size=32, intermediate_size=64, num_hidden_layers=3, vocab_size=128, tie_word_embeddings=True
    )
    model = Qwen3ForCausalLM(config).to(torch.bfloat16)
    parameter = model.lm_head.weight
    tokens = torch.arange(16).reshape(1, -1)
    reference = model(tokens, labels=tokens).loss
    params = dict(model.named_parameters())
    install_fp8_tied_head(model, fp8_backward=True, weight_grad_only=weight_grad_only)
    assert type(model.lm_head) is expected_type
    assert model.model.embed_tokens.weight is model.lm_head.weight is parameter
    assert all(value is params[name] for name, value in model.named_parameters())
    loss = model(tokens, labels=tokens).loss
    torch.testing.assert_close(loss, reference, rtol=0, atol=0)
    loss.backward()
    assert model.model.embed_tokens.weight.grad is parameter.grad
    assert torch.count_nonzero(parameter.grad)


def test_tied_head_refuses_a_loss_that_bypasses_the_output_module():
    config = Qwen3Config(
        hidden_size=32, intermediate_size=64, num_hidden_layers=3, vocab_size=128, tie_word_embeddings=True
    )
    setattr(config, LIGER_APPLIED_CONFIG_ATTR, {"fused_linear_cross_entropy": True})
    model = Qwen3ForCausalLM(config).to(torch.bfloat16)
    with pytest.raises(ValueError, match="fused_linear_cross_entropy"):
        install_fp8_tied_head(model, fp8_backward=True)


def _declines(**overrides):
    """A run this conversion can take, with one fact changed at a time."""
    facts = {
        "capability": (9, 0),
        "world_size": 1,
        "peft": False,
        "fp32_non_ep_params": False,
        "lowp_precision": "bf16",
        "training_dtype": torch.bfloat16,
        "quantized": False,
    }
    facts.update(overrides)
    return fp8_decline_reasons(**facts)


def test_a_one_gpu_bf16_hopper_run_declines_nothing():
    assert _declines() == []
    # The capability floor is the kernel's own, so the cards that run the scaled matmul keep the lever.
    assert _declines(capability=(10, 0)) == []
    assert _declines(capability=None) != []


def test_a_launch_that_cannot_convert_reports_every_reason():
    """A config written for one Hopper GPU reaches aggregation, adapter and quantized launches: the reasons come back
    as a list, and the launcher decides between a warning and an error from them."""
    assert _declines(world_size=8) == ["the launch spans 8 GPUs and the conversion rewrites one model's own weights"]
    assert _declines(peft=True) == ["the run trains an adapter"]
    assert _declines(fp32_non_ep_params=True) == ["the run keeps FP32 non expert parameters"]
    assert _declines(lowp_precision="fp8") == ["the low precision path is fp8"]
    assert _declines(training_dtype=torch.float32) == ["the training dtype is torch.float32"]
    assert _declines(quantized=True) == ["the model carries a quantization config"]
    assert _declines(capability=(8, 9)) == ["no CUDA device at compute capability 9 or newer, this run reports (8, 9)"]
    # Every reason at once: one warning line, in the order the launcher reads the run.
    assert len(_declines(world_size=2, peft=True, quantized=True, capability=None)) == 4


def test_the_capability_reason_follows_the_kernels_floor_not_hopper_alone():
    assert fp8_capability_reason((9, 0)) is None
    assert fp8_capability_reason((10, 0)) is None
    assert "reports (8, 0)" in fp8_capability_reason((8, 0))
    assert "reports None" in fp8_capability_reason(None)


def test_the_outlier_split_reaches_every_named_role_and_exact_projections_stay_bf16():
    config = Qwen3Config(hidden_size=32, intermediate_size=64, num_hidden_layers=4, vocab_size=128)
    model = Qwen3ForCausalLM(config).to(torch.bfloat16)
    count = install_fp8_linears(
        model,
        "all",
        fp8_backward=True,
        outlier_share=0.01,
        outlier_roles=("q_proj", "k_proj", "v_proj", "gate_proj", "down_proj"),
        exact_projections=("o_proj",),
    )
    assert count == 2 * 6
    for layer in model.model.layers[1:3]:
        assert type(layer.self_attn.o_proj) is nn.Linear
        for owner, names in (
            (layer.self_attn, ("q_proj", "k_proj", "v_proj")),
            (layer.mlp, ("gate_proj", "down_proj")),
        ):
            assert all(getattr(owner, name).outlier_share == 0.01 for name in names)


def test_exact_projections_leave_kv_alone_when_it_is_selected_by_name():
    config = Qwen3Config(hidden_size=32, intermediate_size=64, num_hidden_layers=3, vocab_size=128)
    model = Qwen3ForCausalLM(config).to(torch.bfloat16)
    assert install_fp8_linears(model, "off", fp8_backward=True, include_kv=True, exact_projections=("k_proj",)) == 1
    assert type(model.model.layers[1].self_attn.k_proj) is nn.Linear
    assert type(model.model.layers[1].self_attn.v_proj) is FP8Linear


def _split_names(model):
    """Per block, the projections that carry a split, by name."""
    return [
        {
            name
            for owner in (layer.self_attn, layer.mlp)
            for name, module in owner.named_children()
            if getattr(module, "outlier_share", 0.0)
        }
        for layer in model.model.layers[1:-1]
    ]


def test_the_split_reaches_only_the_narrow_roles_unless_the_caller_names_more():
    config = Qwen3Config(hidden_size=32, intermediate_size=64, num_hidden_layers=4, vocab_size=128)
    model = Qwen3ForCausalLM(config).to(torch.bfloat16)
    assert install_fp8_linears(model, "all", fp8_backward=True, outlier_share=0.0016) == 2 * 7
    assert _split_names(model) == [{"q_proj", "o_proj", "down_proj"}] * 2
    assert type(model.model.layers[1].mlp.gate_proj) is FP8Linear
    assert model.model.layers[1].mlp.gate_proj.outlier_share == 0.0


def test_naming_every_role_splits_every_converted_projection_and_an_empty_list_splits_none():
    config = Qwen3Config(hidden_size=32, intermediate_size=64, num_hidden_layers=4, vocab_size=128)
    everything = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    model = Qwen3ForCausalLM(config).to(torch.bfloat16)
    install_fp8_linears(model, "all", fp8_backward=True, outlier_share=0.0016, outlier_roles=everything)
    assert _split_names(model) == [set(everything)] * 2
    model = Qwen3ForCausalLM(config).to(torch.bfloat16)
    install_fp8_linears(model, "all", fp8_backward=True, outlier_share=0.0016, outlier_roles=())
    assert _split_names(model) == [set(), set()]


def test_the_delayed_choice_reaches_every_converted_projection_and_is_off_by_default():
    config = Qwen3Config(hidden_size=32, intermediate_size=64, num_hidden_layers=3, vocab_size=128)
    model = Qwen3ForCausalLM(config).to(torch.bfloat16)
    install_fp8_linears(model, "all", fp8_backward=True, outlier_share=0.0016, outlier_delayed=True)
    attention, mlp = model.model.layers[1].self_attn, model.model.layers[1].mlp
    assert all(getattr(owner, name).outlier_delayed for owner, name in ((attention, "q_proj"), (mlp, "gate_proj")))
    model = Qwen3ForCausalLM(config).to(torch.bfloat16)
    install_fp8_linears(model, "all", fp8_backward=True, outlier_share=0.0016)
    assert not model.model.layers[1].self_attn.q_proj.outlier_delayed
    assert SFTScriptArguments.__dataclass_fields__["sft_fp8_outlier_delayed"].default is False


def test_roles_apply_to_the_kv_projections_selected_by_name():
    config = Qwen3Config(hidden_size=32, intermediate_size=64, num_hidden_layers=3, vocab_size=128)
    model = Qwen3ForCausalLM(config).to(torch.bfloat16)
    install_fp8_linears(
        model, "off", fp8_backward=True, include_kv=True, outlier_share=0.0016, outlier_roles=("k_proj",)
    )
    attention = model.model.layers[1].self_attn
    assert (attention.k_proj.outlier_share, attention.v_proj.outlier_share) == (0.0016, 0.0)


def test_a_split_that_names_no_role_leaves_the_shared_activation_cast_allowed():
    config = Qwen3Config(hidden_size=32, intermediate_size=64, num_hidden_layers=3, vocab_size=128)
    model = Qwen3ForCausalLM(config).to(torch.bfloat16)
    assert install_fp8_linears(
        model, "all", fp8_backward=True, share_activation_cast=True, outlier_share=0.0016, outlier_roles=()
    )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"exact_projections": ("lm_head",)}, "lm_head"),
        ({"outlier_share": 0.01, "outlier_roles": ("q_proj", "lm_head")}, "outlier roles.*lm_head"),
        ({"outlier_share": 1.0}, "outlier share"),
        ({"outlier_share": 0.01, "share_activation_cast": True}, "choose one"),
    ],
)
def test_the_split_refuses_what_it_cannot_do(kwargs, match):
    config = Qwen3Config(hidden_size=32, intermediate_size=64, num_hidden_layers=3, vocab_size=128)
    model = Qwen3ForCausalLM(config).to(torch.bfloat16)
    with pytest.raises(ValueError, match=match):
        install_fp8_linears(model, "all", fp8_backward=True, **kwargs)


def test_sft_splits_the_few_channels_the_probe_measured_by_default():
    fields = SFTScriptArguments.__dataclass_fields__
    assert fields["sft_fp8_outlier_share"].default == 0.0016
    assert fields["sft_fp8_exact_projections"].default_factory() == []


def test_sft_splits_q_o_and_down_by_default_and_refuses_an_unknown_role_at_parse_time():
    assert SFTScriptArguments().sft_fp8_outlier_roles == ["q_proj", "o_proj", "down_proj"]
    assert SFTScriptArguments(sft_fp8_outlier_roles=["gate_proj", "up_proj"]).sft_fp8_outlier_roles == [
        "gate_proj",
        "up_proj",
    ]
    assert SFTScriptArguments(sft_fp8_outlier_roles=[]).sft_fp8_outlier_roles == []
    with pytest.raises(ValueError, match="sft_fp8_outlier_roles.*lm_head"):
        SFTScriptArguments(sft_fp8_outlier_roles=["q_proj", "lm_head"])


@pytest.mark.parametrize(
    ("role", "contraction", "channels"),
    [("q_proj", 2560, 8), ("o_proj", 4096, 8), ("gate_proj", 2560, 8), ("up_proj", 2560, 8), ("down_proj", 9728, 16)],
)
def test_the_default_share_is_the_channel_count_the_probe_measured_at_each_qwen3_4b_width(role, contraction, channels):
    """The probe's share of 0.0016 (``split_sweep``, ``per_role`` channels): 8 channels, 16 at the intermediate width."""
    share = SFTScriptArguments.__dataclass_fields__["sft_fp8_outlier_share"].default
    assert outlier_channels(contraction, share) == channels


@pytest.mark.parametrize("share", [-0.1, 1.0, float("nan"), True])
def test_sft_refuses_an_outlier_share_that_leaves_no_fp8_channel(share):
    with pytest.raises(ValueError, match="sft_fp8_outlier_share"):
        SFTScriptArguments(sft_fp8_outlier_share=share)


def test_sft_warms_the_fp8_linears_up_for_one_step_by_default_and_can_turn_it_off():
    assert SFTScriptArguments.__dataclass_fields__["sft_fp8_warmup_steps"].default == 1
    assert SFTScriptArguments().sft_fp8_warmup_steps == 1
    assert SFTScriptArguments(sft_fp8_warmup_steps=0).sft_fp8_warmup_steps == 0


@pytest.mark.parametrize("steps", [-1, 1.5, True])
def test_sft_refuses_a_warm_up_that_is_not_a_step_count(steps):
    with pytest.raises(ValueError, match="sft_fp8_warmup_steps"):
        SFTScriptArguments(sft_fp8_warmup_steps=steps)


def test_sft_accepts_a_warm_up_longer_than_the_step_graphs_eager_steps():
    """The capture waits the warm up out, so no count is refused for the graph's sake."""
    assert SFTScriptArguments(sft_fp8_warmup_steps=7).sft_fp8_warmup_steps == 7


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
