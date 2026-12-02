#!/usr/bin/env python
"""Check Nemotron's fused activation and selected gate weights against PyTorch."""

from unittest import mock

import pytest
import torch
import torch.nn.functional as F

from halo.distributed.expert_parallel.families import nemotron_h as nemotron_family
from halo.distributed.expert_parallel.moe_layer.compute import EPExpertComputeMixin
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.kernels.nemotron_gate_weights import nemotron_gate_weights
from halo.kernels.relu_squared import FusedReLUSquared, _ReLUSquared, _relu_squared_kernel
from halo.models.moe.family_specs import MoEFamilySpec
from tests.common.harness import gpu_test_main, record_check


def test_relu_squared(dtype, autocast):
    """The bf16 fused output equals PyTorch's rounded to the input's dtype, which is what the next projection reads
    under autocast too; the other dtypes run the eager operators, whose autocast square returns fp32. The gradient,
    rebuilt from the saved output, stays within 1.5x of eager's error against float64."""
    x = torch.randn(259, 1856, device="cuda", dtype=dtype).requires_grad_()
    x.detach()[0, :7] = torch.tensor(
        [0.0, -0.0, float("nan"), float("inf"), -float("inf"), 0.25, -0.25], device="cuda"
    )
    x.detach()[1, :2] = torch.tensor([0.5, -0.5], device="cuda")  # a NaN gradient through either side of the kink
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
        expected = F.relu(x).square()
        actual = FusedReLUSquared()(x)
    grad = torch.randn_like(actual)
    grad[0, :7] = 0
    grad[1, :2] = float("nan")
    (expected_dx,) = torch.autograd.grad(expected, x, grad.to(expected.dtype))
    (actual_dx,) = torch.autograd.grad(actual, x, grad)
    torch.testing.assert_close(
        actual, expected.to(dtype) if dtype is torch.bfloat16 else expected, atol=0, rtol=0, equal_nan=True
    )
    assert torch.equal(actual_dx.isnan(), expected_dx.isnan()), "NaN positions differ from eager"
    exact = 2 * F.relu(x.detach().double()) * grad.double()
    finite = exact.isfinite()
    errors = [(dx[finite].double() - exact[finite]).norm() / exact[finite].norm() for dx in (actual_dx, expected_dx)]
    assert errors[0] <= 1.5 * errors[1] + 1e-6, f"gradient error {errors[0]:.3g} against eager's {errors[1]:.3g}"


def test_hopper_ffn_gate():
    """The Triton FFN takes over only past 6,144 received rows per local expert, on plain bf16 weights, with no
    adapters and no low precision, on SM90; every other call keeps the grouped GEMM base path."""

    def layer(adapters, lowp):
        instance = nemotron_family.EPNemotronHMoELayer.__new__(nemotron_family.EPNemotronHMoELayer)
        torch.nn.Module.__init__(instance)
        instance.experts_per_rank = 16
        instance.act_fn = nemotron_family.ReLUSquaredActivation()
        instance.up_proj = torch.zeros(16, 64, 8, device="cuda", dtype=torch.bfloat16)
        instance.down_proj = torch.zeros(16, 8, 64, device="cuda", dtype=torch.bfloat16)
        instance._expert_adapters_enabled = adapters
        instance._expert_lora_attrs = ("up_proj",) if adapters else ()
        instance._lowp = lowp
        return instance

    rows = nemotron_family.EPNemotronHMoELayer.FUSED_FFN_MIN_ROWS * 16

    def call(count, *, dtype=torch.bfloat16, cap=(9, 0), adapters=False, lowp=None, real_cap=False):
        tokens = torch.zeros(count, 64, device="cuda", dtype=dtype)
        offs = torch.zeros(16, device="cuda", dtype=torch.int32)
        ids = torch.zeros(count, device="cuda", dtype=torch.int32)
        with (
            mock.patch.object(nemotron_family, "gateless_expert_ffn", return_value="triton"),
            mock.patch.object(EPExpertComputeMixin, "_grouped_expert_ffn", return_value="eager"),
        ):
            if real_cap:
                return layer(adapters, lowp)._grouped_expert_ffn(tokens, offs, ids, dtype)
            with mock.patch.object(torch.cuda, "get_device_capability", return_value=cap):
                return layer(adapters, lowp)._grouped_expert_ffn(tokens, offs, ids, dtype)

    assert call(rows) == "triton", "the capped point takes the Triton FFN"
    assert call(rows - 1) == "eager", "one row short of the threshold keeps the base path"
    assert call(rows, cap=(8, 6)) == "eager", "a pre Hopper card keeps the base path"
    assert call(rows, adapters=True) == "eager", "expert adapters keep the base path"
    assert call(rows, lowp=torch.float8_e4m3fn) == "eager", "low precision weights keep the base path"
    assert call(rows, dtype=torch.float16) == "eager", "fp16 tokens keep the base path"
    expected = "triton" if torch.cuda.get_device_capability()[0] == 9 else "eager"
    assert call(rows, real_cap=True) == expected


def test_relu_squared_keeps_other_dtypes_eager():
    """fp16 squares to inf from 256 up and the backward reads the saved output, so the output-only save is bf16
    only: fp16 runs the eager operators and the fused Function refuses it."""
    x = torch.randn(64, 128, device="cuda", dtype=torch.float16).requires_grad_()
    with torch.no_grad():
        fused = FusedReLUSquared()(x)
    torch.testing.assert_close(fused, F.relu(x).square(), atol=0, rtol=0)
    with pytest.raises(AssertionError, match="bf16 only"):
        _ReLUSquared.apply(x)


def test_relu_squared_saves_only_its_output():
    x = torch.randn(259, 1856, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t) or t, lambda t: t):
        out = FusedReLUSquared()(x)
    assert len(saved) == 1 and saved[0].data_ptr() == out.data_ptr()


def test_shared_backward_warms_before_recompute():
    activation = FusedReLUSquared(warm_backward=True)
    x = torch.randn(259, 1856, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    _relu_squared_kernel.device_caches.clear()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        with torch.no_grad():
            activation(x)
        cache = _relu_squared_kernel.device_caches[torch.cuda.current_device()][0]
        assert len(cache) == 2
        output = activation(x)
    torch.autograd.grad(output, x, torch.randn_like(output))
    assert len(cache) == 2


def test_gate_weights(experts, top_k, mode):
    logits = torch.randn(257, experts, device="cuda", requires_grad=True)
    with torch.no_grad():
        logits[0].zero_()
        logits[1, : experts // 2] = 100.0
    bias = torch.randn(experts, device="cuda").mul_(0.01)
    bias[: experts // 2] = 0
    scale, epsilon = 2.5, 1e-20
    normalize = mode != "unnormalized"
    scores = logits.sigmoid()
    idx = (scores.detach() + bias).topk(top_k, sorted=False).indices
    forced = idx.clone()
    if mode == "replay":
        forced[3, 1:] = forced[3, 0]
    picked = scores.gather(1, forced)
    expected = (picked / (picked.sum(1, keepdim=True) + epsilon) if normalize else picked) * scale
    actual = nemotron_gate_weights(scores, forced, scale, epsilon, normalize)
    grad = torch.randn_like(expected)
    (expected_dx,) = torch.autograd.grad(expected, logits, grad, retain_graph=True)
    (actual_dx,) = torch.autograd.grad(actual, logits, grad)
    torch.testing.assert_close(actual, expected, atol=5e-7, rtol=2e-6)
    torch.testing.assert_close(actual_dx, expected_dx, atol=5e-7, rtol=2e-6)
    print(
        f"{experts=} {top_k=} {mode=} weight {(actual - expected).abs().max().item():.3g}, "
        f"gradient {(actual_dx - expected_dx).abs().max().item():.3g}"
    )


@pytest.mark.parametrize("normalize", [True, False], ids=["normalized", "unnormalized"])
def test_gate_weights_backward_matches_finite_differences(normalize):
    """The kernel's own derivative against central differences of that same kernel, so a slip in its analytic form
    cannot hide behind autograd agreeing with itself."""
    experts, top_k, rows = 6, 3, 12
    generator = torch.Generator(device="cuda").manual_seed(11)
    base = torch.rand(rows, experts, device="cuda", generator=generator).mul_(0.6).add_(0.2)
    indices = torch.tensor([0, 0, experts - 1], device="cuda").expand(rows, -1).contiguous()
    upstream = torch.randn(rows, top_k, device="cuda", generator=generator)
    scale, epsilon, step = 2.5, 1e-20, 1e-2

    def weights(scores):
        return nemotron_gate_weights(scores, indices, scale, epsilon, normalize)

    scores = base.clone().requires_grad_(True)
    (analytic,) = torch.autograd.grad((weights(scores) * upstream).sum(), scores)

    upstream64 = upstream.double()
    numeric = torch.empty_like(base)
    for i in range(base.numel()):
        high = base.clone().flatten()
        high[i] += step
        low = high.clone()
        low[i] -= 2 * step
        rise = (weights(high.view(rows, experts)).double() * upstream64).sum()
        fall = (weights(low.view(rows, experts)).double() * upstream64).sum()
        numeric.flatten()[i] = (rise - fall) / (2 * step)

    torch.testing.assert_close(analytic.double(), numeric.double(), rtol=2e-3, atol=2e-4)
    print(f"{normalize=} gradient {(analytic.double() - numeric.double()).abs().max().item():.3g}")


def _routing_layer(cls):
    """A layer of ``cls`` carrying the Nemotron group-limited knobs, without the block an adoption would read."""
    layer = cls.__new__(cls)
    layer.top_k, layer.num_experts = 6, 128
    layer.n_group, layer.topk_group = 8, 4
    layer.norm_topk_prob, layer.routed_scaling_factor = True, 2.5
    layer.FAMILY = MoEFamilySpec(model_types=())  # no native balancing slot: this compares the gate weights alone
    layer._forced_topk_indices, layer._forced_cursor, layer._forced_consumed_total = None, 0, 0
    layer._replay_flip_counts = None
    layer._capture_routing, layer._captured_routing_chunks = False, []
    return layer


def test_family_gate_weights_hook_matches_the_shared_body():
    """The family overrides one seam, not the routing body, so its fused weights and the router gradient they carry
    have to equal the shared body's on identical inputs: lost here, the gate stops training through the combine and
    the model changes instead of running faster."""
    torch.manual_seed(3)
    logits = torch.randn(4096, 128, device="cuda").mul_(1.5)
    upstream = torch.randn(4096, 6, device="cuda")
    results = {}
    for name, cls in (("shared", EPGroupLimitedMoELayerBase), ("fused", nemotron_family.EPNemotronHMoELayer)):
        layer = _routing_layer(cls)
        live = logits.clone().requires_grad_(True)
        indices, weights = EPGroupLimitedMoELayerBase.route_tokens_to_experts(layer, live)
        (grad,) = torch.autograd.grad((weights * upstream).sum(), [live])
        results[name] = (indices, weights.detach(), grad)

    (shared_idx, shared_w, shared_g), (fused_idx, fused_w, fused_g) = results["shared"], results["fused"]
    assert torch.equal(shared_idx, fused_idx), "the two paths select different experts"
    torch.testing.assert_close(fused_w, shared_w, atol=1e-6, rtol=1e-6)
    assert fused_g.abs().max() > 0, "the fused path lost the router gradient through the gate weights"
    torch.testing.assert_close(fused_g, shared_g, atol=1e-5, rtol=1e-5)
    print(
        f"weights {(fused_w - shared_w).abs().max().item():.3g}, "
        f"router gradient {(fused_g - shared_g).abs().max().item():.3g} of {shared_g.abs().max().item():.3g}"
    )


@gpu_test_main(exact_world_size=1, prefix="nemotron_moe_pointwise", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        for autocast in (False, True):
            record_check(checks, f"relu_squared[{dtype}-{autocast}]", lambda: test_relu_squared(dtype, autocast))
    record_check(checks, "relu_squared_saves_only_its_output", test_relu_squared_saves_only_its_output)
    record_check(checks, "relu_squared_keeps_other_dtypes_eager", test_relu_squared_keeps_other_dtypes_eager)
    record_check(checks, "hopper_ffn_gate", test_hopper_ffn_gate)
    record_check(
        checks, "gate_weights_keep_the_router_gradient", test_family_gate_weights_hook_matches_the_shared_body
    )
    for normalize in (True, False):
        record_check(
            checks,
            f"gate_weights_gradcheck[{normalize}]",
            lambda: test_gate_weights_backward_matches_finite_differences(normalize),
        )
    record_check(checks, "shared_backward_warms_before_recompute", test_shared_backward_warms_before_recompute)
    for experts, top_k in ((128, 6), (64, 4), (29, 3)):
        for mode in ("normalized", "unnormalized", "replay"):
            record_check(
                checks, f"gate_weights[{experts}-{top_k}-{mode}]", lambda: test_gate_weights(experts, top_k, mode)
            )
    return {"checks": checks}


if __name__ == "__main__":
    run()
