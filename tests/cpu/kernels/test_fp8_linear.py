import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from halo.kernels.lowp import fp8_cast, fp8_linear
from tests.common.fake_cuda import CudaLike


def _state(x):
    return fp8_linear.FP8State(activation=fp8_linear._DelayedScale.like(x), gradient=fp8_linear._DelayedScale.like(x))


def _scaled_mm(a, b, scale_a, scale_b, *, out_dtype, use_fast_accum):
    """What ``torch._scaled_mm`` accepts: a row major first operand and a column major second one, nothing else.

    cuBLASLt refuses any other pair with "Only multiplication of row-major and column-major matrices is supported",
    so the second operand is checked for the transposed view's strides and not for contiguity.
    """
    assert a.dtype == b.dtype == torch.float8_e4m3fn
    assert a.is_contiguous(), f"the first operand must be row major, got strides {a.stride()}"
    assert b.stride() == (1, b.shape[0]), f"the second operand must be column major, got strides {b.stride()}"
    assert scale_a.ndim == 0 and scale_b.ndim == 0
    assert out_dtype == torch.bfloat16 and use_fast_accum
    _scaled_mm.calls.append((a.shape[0], b.shape[1], a.shape[1]))
    return ((a.float() * scale_a) @ (b.float() * scale_b)).to(out_dtype)


_scaled_mm.calls = []


@pytest.mark.parametrize(("contraction", "cols"), [(64, 48), (2560, 1024), (32, 151936)])
def test_the_three_gemms_take_the_operand_orientations_the_sweep_timed(monkeypatch, contraction, cols):
    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    _scaled_mm.calls = []
    rng = torch.Generator().manual_seed(7)
    x = torch.randn(2, 32, contraction, generator=rng, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(cols, contraction, generator=rng, dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(2, 32, cols, generator=rng, dtype=torch.bfloat16)
    state = _state(x.reshape(-1, contraction))
    y = fp8_linear._FP8LinearFunction.apply(x, w, state, True)
    dx, dw = torch.autograd.grad(y, (x, w), g)
    assert _scaled_mm.calls == [(64, cols, contraction), (64, contraction, cols), (cols, contraction, 64)]
    ref = F.linear(x, w)
    ref_dx, ref_dw = torch.autograd.grad(ref, (x, w), g)
    for actual, expected in zip((y, dx, dw), (ref, ref_dx, ref_dw), strict=True):
        assert actual.dtype == expected.dtype == torch.bfloat16
        error = (actual.float() - expected.float()).norm() / expected.float().norm()
        assert error < 0.1


def test_backward_in_bf16_leaves_the_gradients_exact(monkeypatch):
    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    _scaled_mm.calls = []
    rng = torch.Generator().manual_seed(11)
    x = torch.randn(64, 32, generator=rng, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(48, 32, generator=rng, dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(64, 48, generator=rng, dtype=torch.bfloat16)
    y = fp8_linear._FP8LinearFunction.apply(x, w, _state(x), False)
    dx, dw = torch.autograd.grad(y, (x, w), g)
    ref_dx, ref_dw = torch.autograd.grad(F.linear(x, w), (x, w), g)
    assert len(_scaled_mm.calls) == 1
    torch.testing.assert_close(dx, ref_dx, rtol=0, atol=0)
    torch.testing.assert_close(dw, ref_dw, rtol=0, atol=0)


def test_the_activation_scale_is_the_abs_max_of_the_previous_call(monkeypatch):
    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    _scaled_mm.calls = []
    scales = []
    real = fp8_linear._scaled

    def record(a, b, scale_a, scale_b):
        scales.append(float(scale_a))
        return real(a, b, scale_a, scale_b)

    monkeypatch.setattr(fp8_linear, "_scaled", record)
    w = torch.full((32, 32), 0.5, dtype=torch.bfloat16)
    state = _state(torch.zeros(32, 32, dtype=torch.bfloat16))
    first = torch.full((32, 32), 2.0, dtype=torch.bfloat16)
    second = torch.full((32, 32), 4.0, dtype=torch.bfloat16)
    fp8_linear._FP8LinearFunction.apply(first, w, state, False)
    fp8_linear._FP8LinearFunction.apply(second, w, state, False)
    torch.testing.assert_close(torch.tensor(scales[0]), torch.tensor(2.0 / 448))
    torch.testing.assert_close(torch.tensor(scales[1]), torch.tensor(2.0 / 448))
    torch.testing.assert_close(state.activation.amax, torch.tensor(4.0))


def test_a_weight_is_quantized_by_its_own_abs_max_every_call(monkeypatch):
    """No weight cache: the step holds nothing, so the weight casts at its own current amax each call and the backward
    replays the transpose at the amax the forward snapshot."""
    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    _scaled_mm.calls = []
    amaxes = []
    real = fp8_linear.cast

    def counting(x, amax, **kwargs):
        amaxes.append((x is w, float(amax)))
        return real(x, amax, **kwargs)

    monkeypatch.setattr(fp8_linear, "cast", counting)
    w = torch.randn(32, 32, dtype=torch.bfloat16)
    state = _state(torch.zeros(32, 32, dtype=torch.bfloat16))
    x = torch.randn(32, 32, dtype=torch.bfloat16)
    for _ in range(2):
        fp8_linear._FP8LinearFunction.apply(x, w, state, False)
    weight_casts = [amax for is_weight, amax in amaxes if is_weight]
    assert len(weight_casts) == 2
    torch.testing.assert_close(torch.tensor(weight_casts), torch.full((2,), float(w.abs().amax())))
    torch.testing.assert_close(state.activation.amax, torch.tensor(float(x.abs().amax())))


def test_a_primed_linear_constructs_no_scalar_from_the_host(monkeypatch):
    x = torch.ones(16, 32, dtype=torch.bfloat16)
    w = torch.full((48, 32), 2.0, dtype=torch.bfloat16)
    state = _state(x)
    state.activation.cast(x, extended=False)
    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    _scaled_mm.calls = []

    def reject_host_scalar(*_args):
        pytest.fail("The forward must allocate the weight amax on device.")

    monkeypatch.setattr(fp8_linear, "scalar", reject_host_scalar)
    output = fp8_linear._FP8LinearFunction.apply(x, w, state, False)
    torch.testing.assert_close(output, F.linear(x, w), rtol=0, atol=0)


def test_the_backward_replays_the_forward_scales_without_saving_fp8_operands(monkeypatch):
    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    _scaled_mm.calls = []
    replayed = []
    real = fp8_linear.cast_transposed

    def record(x, amax):
        replayed.append((x.shape, float(amax)))
        return real(x, amax)

    monkeypatch.setattr(fp8_linear, "cast_transposed", record)
    rng = torch.Generator().manual_seed(19)
    x = torch.randn(16, 32, generator=rng, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(48, 32, generator=rng, dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(16, 48, generator=rng, dtype=torch.bfloat16)
    y = fp8_linear._FP8LinearFunction.apply(x, w, _state(x), True)
    torch.autograd.grad(y, (x, w), g)
    # The weight's transpose for the dgrad, then the input's for the wgrad, each at the forward's own amax.
    assert [shape for shape, _ in replayed] == [(48, 32), (16, 32)]
    torch.testing.assert_close(torch.tensor(replayed[0][1]), w.abs().amax().float())
    torch.testing.assert_close(torch.tensor(replayed[1][1]), x.abs().amax().float())


def test_retaining_the_weight_transpose_matches_recasting(monkeypatch):
    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    _scaled_mm.calls = []
    rng = torch.Generator().manual_seed(23)
    x = torch.randn(16, 32, generator=rng, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(48, 32, generator=rng, dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(16, 48, generator=rng, dtype=torch.bfloat16)
    recast = fp8_linear._FP8LinearFunction.apply(x, w, _state(x), True, False)
    expected = torch.autograd.grad(recast, (x, w), g)
    real = fp8_linear.cast_transposed

    def record(operand, amax):
        assert operand.shape == x.shape
        return real(operand, amax)

    monkeypatch.setattr(fp8_linear, "cast_transposed", record)
    retained = fp8_linear._FP8LinearFunction.apply(x, w, _state(x), True, True)
    torch.testing.assert_close(retained, recast, rtol=0, atol=0)
    for actual, reference in zip(torch.autograd.grad(retained, (x, w), g), expected, strict=True):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    assert fp8_linear._forward_bytes(16, 32, 48, retain_weight_transpose=True) == (
        fp8_linear._forward_bytes(16, 32, 48) + w.numel()
    )


def test_sibling_projections_share_cast_and_match_independent_delayed_scales(monkeypatch):
    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    _scaled_mm.calls = []
    rng = torch.Generator().manual_seed(29)
    owner = nn.Module()
    shared = fp8_linear.SharedActivationCast(owner)
    x = torch.randn(16, 32, generator=rng, dtype=torch.bfloat16)
    weights = [torch.randn(48, 32, generator=rng, dtype=torch.bfloat16, requires_grad=True) for _ in range(2)]
    independent = [_state(x) for _ in weights]
    grouped = [_state(x) for _ in weights]
    for state in grouped:
        state.shared_activation = shared
    owner.forward = lambda value: tuple(
        fp8_linear._FP8LinearFunction.apply(value, w, state, True) for w, state in zip(weights, grouped, strict=True)
    )
    for factor in (4, 1, 2):
        value = (x * factor).requires_grad_()
        expected = tuple(
            fp8_linear._FP8LinearFunction.apply(value, w, state, True)
            for w, state in zip(weights, independent, strict=True)
        )
        with monkeypatch.context() as context:
            calls = []
            real = fp8_linear._DelayedScale.cast

            def count(self, *args, **kwargs):
                calls.append(self)
                return real(self, *args, **kwargs)

            context.setattr(fp8_linear._DelayedScale, "cast", count)
            actual = owner(value)
        assert len(calls) == 1
        assert shared.source is None and shared.result is None
        for result, reference in zip(actual, expected, strict=True):
            torch.testing.assert_close(result, reference, rtol=0, atol=0)
        reference_grads = torch.autograd.grad(sum(y.float().sum() for y in expected), (value, *weights))
        results = torch.autograd.grad(sum(y.float().sum() for y in actual), (value, *weights))
        for result, reference in zip(results, reference_grads, strict=True):
            torch.testing.assert_close(result, reference, rtol=0, atol=0)


def test_weight_gradient_mode_preserves_logits_and_input_gradient(monkeypatch):
    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    _scaled_mm.calls = []
    rng = torch.Generator().manual_seed(31)
    x = torch.randn(16, 32, generator=rng, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(151936, 32, generator=rng, dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(16, 151936, generator=rng, dtype=torch.bfloat16)
    expected = F.linear(x, w)
    expected_x, expected_w = torch.autograd.grad(expected, (x, w), g)
    actual = fp8_linear._FP8WeightGradFunction.apply(x, w)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert _scaled_mm.calls == []
    actual_x, actual_w = torch.autograd.grad(actual, (x, w), g)
    assert _scaled_mm.calls == [(151936, 32, 16)]
    torch.testing.assert_close(actual_x, expected_x, rtol=0, atol=0)
    error = (actual_w.float() - expected_w.float()).norm() / expected_w.float().norm()
    assert error < 0.1


def test_a_rejected_scaled_matmul_falls_back_to_bf16(monkeypatch):
    def rejected(*args, **kwargs):
        raise RuntimeError("CUBLAS_STATUS_NOT_SUPPORTED")

    monkeypatch.setattr(torch, "_scaled_mm", rejected)
    rng = torch.Generator().manual_seed(3)
    x = torch.randn(16, 32, generator=rng, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(48, 32, generator=rng, dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(16, 48, generator=rng, dtype=torch.bfloat16)
    y = fp8_linear._FP8LinearFunction.apply(x, w, _state(x), True)
    dx, dw = torch.autograd.grad(y, (x, w), g)
    ref_dx, ref_dw = torch.autograd.grad(F.linear(x, w), (x, w), g)
    torch.testing.assert_close(y, F.linear(x, w), rtol=0, atol=0)
    torch.testing.assert_close(dx, ref_dx, rtol=0, atol=0)
    torch.testing.assert_close(dw, ref_dw, rtol=0, atol=0)


def test_a_real_fault_propagates(monkeypatch):
    def fault(*args, **kwargs):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(torch, "_scaled_mm", fault)
    x = torch.ones(16, 32, dtype=torch.bfloat16)
    w = torch.ones(48, 32, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="out of memory"):
        fp8_linear._FP8LinearFunction.apply(x, w, _state(x), False)


@pytest.mark.parametrize(
    ("rows", "contraction", "cols", "expected"),
    [
        # The sweep's verdict: the wide projections win from 4096 tokens up, the 1024 column kv pair never does, and the
        # 1024 token block the sweep timed at 1.02x is inside the margin.
        (4096, 2560, 9728, True),
        (16384, 9728, 2560, True),
        (8192, 4096, 2560, True),
        (1024, 4096, 2560, False),
        (4096, 2560, 1024, False),
        (4096, 1024, 2560, False),
        (512, 2560, 9728, False),
    ],
)
def test_the_shape_gate_is_the_sweep_verdict_in_cost_form(monkeypatch, rows, contraction, cols, expected):
    monkeypatch.setattr(fp8_linear, "fused_casts", lambda tensor: True)
    x = torch.zeros(1, dtype=torch.bfloat16)
    assert fp8_linear.eligible(rows, contraction, cols, x) is expected


def test_the_gate_prices_the_casts_it_charges_a_step():
    """What the gate weighs: the GEMM at a measured rate, the cast traffic a step of this shape moves, and the
    launches. The gate is deliberately stricter than the sweep at the smallest batches."""
    wins = [r for r in (1024, 2048, 4096, 8192, 16384, 32768) if fp8_linear._cost_wins(r, 2560, 9728, True)]
    assert wins[0] == 2048
    assert fp8_linear._cost_wins(32768, 2560, 9728, True)
    # A step of three GEMMs amortizes its casts over three times the FLOPs, so a backward shape crosses earlier than
    # the same shape's forward alone: the 2560 x 4096 pair needs 4096 tokens for a forward and 2048 with the backward.
    assert not fp8_linear._cost_wins(2048, 2560, 4096, False)
    assert fp8_linear._cost_wins(4096, 2560, 4096, False)
    assert fp8_linear._cost_wins(2048, 2560, 4096, True)


def test_a_replayed_run_prices_a_cast_as_kernels_and_not_as_launches(monkeypatch):
    """A step a CUDA graph replays pays no CPU launch for its casts, so the shapes it qualifies are the ones it
    replays: every covered projection qualifies at 1024 tokens, and the narrow kv pair still does not."""
    monkeypatch.setattr(fp8_linear, "fused_casts", lambda tensor: True)
    x = torch.zeros(1, dtype=torch.bfloat16)
    assert not fp8_linear.eligible(1024, 2560, 9728, x), "an eager step of 1024 tokens pays the launches"
    fp8_linear.set_launch_free(True)
    try:
        assert fp8_linear.launch_free()
        assert fp8_linear.eligible(1024, 2560, 9728, x)
        assert fp8_linear.eligible(1024, 2560, 4096, x)
        assert fp8_linear.eligible(1024, 9728, 2560, x)
        assert not fp8_linear.eligible(1024, 2560, 1024, x), "the 1024 column kv pair misses on its GEMM rate"
    finally:
        fp8_linear.set_launch_free(False)
    assert not fp8_linear.launch_free() and not fp8_linear.eligible(1024, 2560, 9728, x)


def test_narrow_projection_cost_uses_the_measured_kv_rate():
    assert not fp8_linear._cost_wins(4096, 2560, 1024, True, use_kv_cost=True)
    assert fp8_linear._cost_wins(16384, 2560, 1024, True, use_kv_cost=True)
    assert not fp8_linear._cost_wins(16384, 2560, 1024, True)


def test_a_device_without_the_scaled_matmul_is_declined():
    x = torch.ones(4096, 2560, dtype=torch.bfloat16)
    assert not fp8_linear.eligible(4096, 2560, 9728, x)


def test_cpu_forward_preserves_parameter_and_uses_bf16():
    linear = nn.Linear(32, 64, bias=False, dtype=torch.bfloat16)
    weight = linear.weight
    x = torch.ones(4096, 32, dtype=torch.bfloat16)
    expected = linear(x)
    fp8_linear.FP8Linear.convert_(linear, fp8_backward=True)
    assert dict(linear.named_parameters()) == {"weight": weight}
    assert linear.weight is weight
    assert "_fp8_state" not in linear.__dict__
    torch.testing.assert_close(linear(x), expected, rtol=0, atol=0)


def test_the_backward_scratch_is_the_gradient_pair_plus_one_operand_cast(monkeypatch):
    """What a backward holds, at the point the two casts overlap: never both GEMMs' operands at once."""
    rows, contraction, cols = 64, 32, 48
    gradient, inputs, weights = rows * cols, rows * contraction, contraction * cols
    both = fp8_linear._backward_bytes(rows, contraction, cols, dgrad=True, wgrad=True, copy_grad=False)
    dgrad = fp8_linear._backward_bytes(rows, contraction, cols, dgrad=True, wgrad=False, copy_grad=False)
    wgrad = fp8_linear._backward_bytes(rows, contraction, cols, dgrad=False, wgrad=True, copy_grad=False)
    # The dgrad is cast first and dropped before the wgrad's operand is written, so the wgrad's scratch is the high mark.
    assert both == max(dgrad + gradient, wgrad + 2 * inputs) == wgrad + 2 * inputs
    assert both < dgrad + wgrad
    assert wgrad == gradient + inputs + 2 * weights
    # A gradient autograd could not hand over contiguous costs its own copy first.
    copied = fp8_linear._backward_bytes(rows, contraction, cols, dgrad=True, wgrad=True, copy_grad=True)
    assert copied == 2 * gradient + both


def test_the_workspace_guard_counts_free_and_reusable_bytes(monkeypatch):
    x = torch.zeros(1, dtype=torch.bfloat16)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (1000, 140 * 2**30))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 400)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 100)
    assert fp8_linear._workspace_fits(x, 1300) is True
    assert fp8_linear._workspace_fits(x, 1301) is False


def test_the_forward_scratch_is_the_two_operand_casts_and_the_output():
    rows, contraction, cols = 64, 32, 48
    assert (
        fp8_linear._forward_bytes(rows, contraction, cols) == rows * contraction + contraction * cols + 2 * rows * cols
    )


def test_a_gradient_autograd_hands_over_strided_is_made_contiguous_before_its_cast(monkeypatch):
    """The one buffer the backward holds across both GEMMs, priced by ``copy_grad``, is the stand in gradient's copy."""
    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    _scaled_mm.calls = []
    cast_inputs = []
    real = fp8_linear._DelayedScale.cast

    def record(self, x, **kwargs):
        cast_inputs.append(x.is_contiguous())
        return real(self, x, **kwargs)

    monkeypatch.setattr(fp8_linear._DelayedScale, "cast", record)
    rng = torch.Generator().manual_seed(29)
    x = torch.randn(8, 32, generator=rng, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(48, 32, generator=rng, dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(48, 8, generator=rng, dtype=torch.bfloat16).t()
    assert not g.is_contiguous()
    y = fp8_linear._FP8LinearFunction.apply(x, w, _state(x), True)
    dx, dw = torch.autograd.grad(y, (x, w), g)
    assert cast_inputs[-1] is True
    ref_dx, ref_dw = torch.autograd.grad(F.linear(x, w), (x, w), g)
    for actual, expected in ((dx, ref_dx), (dw, ref_dw)):
        error = (actual.float() - expected.float()).norm() / expected.float().norm()
        assert error < 0.1


def test_a_capture_advances_the_delayed_scale_by_a_copy_instead_of_a_swap(monkeypatch):
    """A replay runs the cast's own launch and none of the Python around it, so the abs-max a step measures has to reach
    the buffer the next replay reads. Outside a capture the two names swap, as they do for an eager step."""
    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    _scaled_mm.calls = []
    scales = []
    real = fp8_linear._scaled

    def record(a, b, scale_a, scale_b):
        scales.append(float(scale_a))
        return real(a, b, scale_a, scale_b)

    monkeypatch.setattr(fp8_linear, "_scaled", record)
    w = torch.full((32, 32), 0.5, dtype=torch.bfloat16)
    capturing = [True]
    monkeypatch.setattr(fp8_linear, "_capturing", lambda: capturing[0])
    state = _state(torch.zeros(32, 32, dtype=torch.bfloat16))
    for magnitude in (2.0, 4.0):
        fp8_linear._FP8LinearFunction.apply(torch.full((32, 32), magnitude, dtype=torch.bfloat16), w, state, False)
    # The capture measured 4.0 while dividing by 2.0, and both buffers hold 4.0 afterwards, so the buffer the replayed
    # launch reads carries this step's measurement into the next one.
    torch.testing.assert_close(state.activation.amax, torch.tensor(4.0))
    torch.testing.assert_close(state.activation.next_amax, torch.tensor(4.0))
    fp8_linear._FP8LinearFunction.apply(torch.full((32, 32), 1.0, dtype=torch.bfloat16), w, state, False)
    torch.testing.assert_close(torch.tensor(scales[-1]), torch.tensor(4.0 / 448))
    # Eager again: the two names swap instead, so the buffer the next call reads holds 8.0 and the other keeps 1.0, the
    # measurement the capture before it left behind.
    capturing[0] = False
    fp8_linear._FP8LinearFunction.apply(torch.full((32, 32), 8.0, dtype=torch.bfloat16), w, state, False)
    torch.testing.assert_close(state.activation.amax, torch.tensor(8.0))
    torch.testing.assert_close(state.activation.next_amax, torch.tensor(1.0))


def test_a_capture_does_not_query_the_allocator_for_workspace(monkeypatch):
    """The eager steps price the scratch, and a replay asks for nothing the capture did not already hand out; the query
    is also one a replay could not take again, so it is not made."""

    def refuse(device):
        raise AssertionError("a capture must not query device memory")

    monkeypatch.setattr(torch.cuda, "mem_get_info", refuse)
    monkeypatch.setattr(fp8_linear, "_capturing", lambda: True)
    assert fp8_linear._workspace_fits(torch.zeros(1, dtype=torch.bfloat16), 2**40) is True


def test_a_capture_does_not_create_the_scale_state_inside_the_graph_pool(monkeypatch):
    """The state's buffers would be pool tensors the graph reuses and outlives, so a projection whose first eligible call
    lands inside a capture declines that step and takes the state on the next eager one."""
    linear = nn.Linear(32, 48, bias=False, dtype=torch.bfloat16)
    fp8_linear.FP8Linear.convert_(linear, fp8_backward=True)
    like = torch.zeros(8, 32, dtype=torch.bfloat16)
    monkeypatch.setattr(fp8_linear, "_capturing", lambda: True)
    assert linear._scales(like) is None
    assert "_fp8_state" not in vars(linear)
    monkeypatch.setattr(fp8_linear, "_capturing", lambda: False)
    state = linear._scales(like)
    assert state is not None and linear._scales(like) is state


def test_an_unaligned_token_count_is_a_cost_and_not_a_decline(monkeypatch):
    """``rows % 16`` declined every projection of a step whose tokens are not a multiple of 16, silently and in both
    directions. A caller that pads takes the shape on its cost; one that holds operands at the rows they have (an emitted
    operand) still needs the alignment, and a forward alone never did."""
    monkeypatch.setattr(fp8_linear, "fused_casts", lambda tensor: True)
    x = torch.zeros(1, dtype=torch.bfloat16)
    assert [fp8_linear._padded_rows(rows) for rows in (1, 16, 3000, 3008, 5000, 9000)] == [
        16,
        16,
        3008,
        3008,
        5008,
        9008,
    ]
    # A hidden point at 9000 tokens arms the two wide MLP projections once the caller pads, where the modulo test declined
    # the whole step; the narrow pair still misses on its GEMM rate, so the verdict is the cost's and not the alignment's.
    assert fp8_linear.eligible(9000, 2560, 9728, x, pad_rows=True) is True
    assert fp8_linear.eligible(9000, 2560, 1024, x, pad_rows=True) is False
    assert fp8_linear.eligible(9000, 2560, 9728, x) is False, "a caller that does not pad keeps the alignment"
    assert fp8_linear.eligible(9008, 2560, 9728, x) is True
    # A forward alone never needed it, with or without the promise.
    assert fp8_linear.eligible(9000, 2560, 9728, x, fp8_backward=False) is True
    # Below the crossover the padded shape stays declined, and the cost is the reason.
    assert fp8_linear.eligible(100, 2560, 9728, x, pad_rows=True) is False


def test_an_unaligned_count_pays_for_its_tail_at_the_boundary():
    """The aligned count that first wins is 1248 rows for the 2560 by 9728 projection. Every count that rounds up to it
    does the same FP8 GEMMs over fewer real FLOPs and also copies a tail in, so none of them wins."""
    assert fp8_linear._cost_wins(1248, 2560, 9728, True) is True
    assert [fp8_linear._cost_wins(rows, 2560, 9728, True) for rows in (1233, 1240, 1247)] == [False, False, False]


def test_an_unaligned_row_count_pads_its_gemms_and_drops_the_tail(monkeypatch):
    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    _scaled_mm.calls = []
    rng = torch.Generator().manual_seed(31)
    x = torch.randn(3000, 32, generator=rng, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(48, 32, generator=rng, dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(3000, 48, generator=rng, dtype=torch.bfloat16)
    y = fp8_linear._FP8LinearFunction.apply(x, w, _state(x), True)
    dx, dw = torch.autograd.grad(y, (x, w), g)
    # The forward's M, the dgrad's M and the wgrad's K all run at the padded token count.
    assert _scaled_mm.calls == [(3008, 48, 32), (3008, 32, 48), (48, 32, 3008)]
    assert y.shape == (3000, 48) and dx.shape == (3000, 32) and dw.shape == (48, 32)
    ref_dx, ref_dw = torch.autograd.grad(F.linear(x, w), (x, w), g)
    assert y.shape == (3000, 48) and ref_dx.shape == (3000, 32) and ref_dw.shape == (48, 32)
    for actual, expected in ((y, F.linear(x, w)), (dx, ref_dx), (dw, ref_dw)):
        assert actual.dtype == expected.dtype == torch.bfloat16
        error = (actual.float() - expected.float()).norm() / expected.float().norm()
        assert error < 0.1


def test_the_zero_tail_moves_no_number_the_weight_gradient_uses(monkeypatch):
    """The same call made on the padded token count with a real zero tail is the call the unaligned shape makes: one
    weight gradient, one activation scale."""
    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    _scaled_mm.calls = []
    rng = torch.Generator().manual_seed(37)
    x = torch.randn(3000, 32, generator=rng, dtype=torch.bfloat16)
    w = torch.randn(48, 32, generator=rng, dtype=torch.bfloat16)
    g = torch.randn(3000, 48, generator=rng, dtype=torch.bfloat16)
    x_wide = torch.cat([x, torch.zeros(8, 32, dtype=torch.bfloat16)])
    g_wide = torch.cat([g, torch.zeros(8, 48, dtype=torch.bfloat16)])
    narrow, wide = _state(x), _state(x_wide)
    weight = w.clone().requires_grad_()
    (dw,) = torch.autograd.grad(fp8_linear._FP8LinearFunction.apply(x, weight, narrow, True), (weight,), g)
    (dw_wide,) = torch.autograd.grad(
        fp8_linear._FP8LinearFunction.apply(x_wide, weight, wide, True), (weight,), g_wide
    )
    torch.testing.assert_close(dw, dw_wide, rtol=1e-5, atol=0)
    torch.testing.assert_close(narrow.activation.amax, wide.activation.amax, rtol=0, atol=0)
    torch.testing.assert_close(narrow.gradient.amax, wide.gradient.amax, rtol=0, atol=0)


def test_the_scored_points_pad_nothing_so_their_calls_are_the_ones_measured(monkeypatch):
    """Every scored point's tokens a micro batch are a multiple of 16, so no tail is emitted and the nine measured
    calls keep the operands they were measured with."""
    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    _scaled_mm.calls = []
    for rows in (1024, 2048, 4096, 8192, 16384, 32768):
        assert fp8_linear._padded_rows(rows) == rows
    pads = []
    real_pad = F.pad
    monkeypatch.setattr(fp8_linear.F, "pad", lambda *a, **k: pads.append(a) or real_pad(*a, **k))
    rng = torch.Generator().manual_seed(41)
    x = torch.randn(16, 32, generator=rng, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(48, 32, generator=rng, dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(16, 48, generator=rng, dtype=torch.bfloat16)
    y = fp8_linear._FP8LinearFunction.apply(x, w, _state(x), True)
    torch.autograd.grad(y, (x, w), g)
    assert pads == []
    assert _scaled_mm.calls == [(16, 48, 32), (16, 32, 48), (48, 32, 16)]


def test_a_forward_alone_pads_nothing(monkeypatch):
    """Only the FP8 backward needs the aligned count, so a forward alone keeps the rows it has."""
    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    _scaled_mm.calls = []
    pads = []
    real_pad = F.pad
    monkeypatch.setattr(fp8_linear.F, "pad", lambda *a, **k: pads.append(a) or real_pad(*a, **k))
    rng = torch.Generator().manual_seed(43)
    x = torch.randn(3000, 32, generator=rng, dtype=torch.bfloat16)
    w = torch.randn(48, 32, generator=rng, dtype=torch.bfloat16)
    y = fp8_linear._FP8LinearFunction.apply(x, w, _state(x), False)
    assert pads == [] and y.shape == (3000, 48)
    assert _scaled_mm.calls == [(3000, 48, 32)]


def test_a_sibling_that_reuses_the_shared_cast_does_not_pad_again(monkeypatch):
    """The first sibling pads the input and caches the cast at the padded count; the others read it."""
    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    _scaled_mm.calls = []
    pads = []
    real_pad = F.pad
    monkeypatch.setattr(fp8_linear.F, "pad", lambda *a, **k: pads.append(a[0].shape) or real_pad(*a, **k))
    rng = torch.Generator().manual_seed(47)
    x = torch.randn(40, 32, generator=rng, dtype=torch.bfloat16)
    weights = [torch.randn(48, 32, generator=rng, dtype=torch.bfloat16) for _ in range(2)]
    owner = nn.Module()
    shared = fp8_linear.SharedActivationCast(owner)
    shared.active = True
    states = [
        fp8_linear.FP8State(
            activation=fp8_linear._DelayedScale.like(x),
            gradient=fp8_linear._DelayedScale.like(x),
            shared_activation=shared,
        )
        for _ in weights
    ]
    outputs = [fp8_linear._FP8LinearFunction.apply(x, w, s, True) for w, s in zip(weights, states, strict=True)]
    assert [tuple(o.shape) for o in outputs] == [(40, 48), (40, 48)]
    assert pads == [torch.Size([40, 32])], "one padded copy of the input for both siblings"
    assert _scaled_mm.calls == [(48, 48, 32), (48, 48, 32)]


def _outlier_inputs(rows, contraction=16, cols=8, outliers=(3,)):
    """Small integers an E4M3 grid holds exactly at the abs-max of the ordinary channels, with a few channels three
    orders of magnitude above them. The outliers' weights are small, so the product of the rest is not swamped in the
    BF16 output: it is exact in FP8 at the ordinary channels' own scale and not at the outliers'. The rows repeat one
    block of sixteen, so every column's abs-max is the same at any row count."""
    rng = torch.Generator().manual_seed(5)
    block = torch.randint(-2, 3, (16, contraction), generator=rng).float()
    block[:, list(outliers)] = 3000.0 * torch.randint(1, 3, (16, len(outliers)), generator=rng) / 2
    w = torch.randint(-2, 3, (cols, contraction), generator=rng).float()
    w[:, list(outliers)] = 2.0**-8
    return block.repeat(-(-rows // 16), 1)[:rows].bfloat16(), w.bfloat16()


def test_the_split_reconstructs_the_exact_product_where_the_rest_is_exact_in_fp8(monkeypatch):
    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    _scaled_mm.calls = []
    x, w = _outlier_inputs(16)
    out, input_amax, weight_amax = fp8_linear._split_matmul(x, w, 0.01)
    torch.testing.assert_close(out, F.linear(x, w), rtol=0, atol=0)
    assert float(input_amax) == float(x.abs().amax()) and float(weight_amax) == float(w.abs().amax())
    # the same operands through one tensor scale land the outlier's abs-max on every ordinary channel
    plain = fp8_linear._FP8LinearFunction.apply(x, w, _state(x), False)
    assert not torch.equal(plain, F.linear(x, w))


def test_the_split_takes_the_channels_that_carry_the_most_output(monkeypatch):
    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    chosen = []
    real = fp8_linear.cast

    def record(x, amax, **kwargs):
        if kwargs.get("keep") is not None and x.shape[0] == 16:
            chosen.append(sorted((kwargs["keep"] == 0).nonzero().flatten().tolist()))
        return real(x, amax, **kwargs)

    monkeypatch.setattr(fp8_linear, "cast", record)
    x, w = _outlier_inputs(16, contraction=64, outliers=(5, 40))
    fp8_linear._split_matmul(x, w, 0.01)
    assert chosen[0] == sorted({5, 40} | set(chosen[0])) and len(chosen[0]) == fp8_linear.outlier_channels(64, 0.01)
    assert {5, 40} <= set(chosen[0])


@pytest.mark.parametrize("rows", [16, 64, 256])
def test_the_split_does_not_depend_on_the_row_count(monkeypatch, rows):
    """Rows repeat one block, so every column's abs-max is the same at any count: the choice, the scales and each row
    of the output are then the same at 16, 64 and 256 rows."""
    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    reference_x, w = _outlier_inputs(16, contraction=64, outliers=(5, 40))
    reference, _, _ = fp8_linear._split_matmul(reference_x, w, 0.01)
    x, _ = _outlier_inputs(rows, contraction=64, outliers=(5, 40))
    out, _, _ = fp8_linear._split_matmul(x, w, 0.01)
    torch.testing.assert_close(out[:16], reference, rtol=0, atol=0)
    torch.testing.assert_close(out, reference.repeat(rows // 16, 1), rtol=0, atol=0)


@pytest.mark.parametrize("rows", [1, 7, 33, 100])
def test_the_split_forward_takes_a_row_count_that_is_not_a_multiple_of_sixteen(monkeypatch, rows):
    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    x, w = _outlier_inputs(rows, contraction=48, outliers=(2, 30))
    out, _, _ = fp8_linear._split_matmul(x, w, 0.01)
    assert out.shape == (rows, w.shape[0])
    torch.testing.assert_close(out, F.linear(x, w), rtol=0, atol=0)


def test_a_split_call_at_an_unaligned_count_pads_its_gemms_and_drops_the_tail(monkeypatch):
    """The split and the padding compose: the exact channels and both abs-maxes are read over rows that include a zero
    tail, which changes none of them, and every GEMM runs at the aligned count."""
    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    _scaled_mm.calls = []
    rng = torch.Generator().manual_seed(53)
    x, w = _outlier_inputs(100, contraction=64, cols=48, outliers=(5,))
    x = (x.float() + 0.01 * torch.randn(100, 64, generator=rng)).bfloat16().requires_grad_()
    w = w.requires_grad_()
    g = torch.randn(100, 48, generator=rng, dtype=torch.bfloat16)
    y = fp8_linear._FP8LinearFunction.apply(x, w, _state(x), True, False, 0.01)
    dx, dw = torch.autograd.grad(y, (x, w), g)
    assert y.shape == (100, 48) and dx.shape == (100, 64) and dw.shape == (48, 64)
    assert _scaled_mm.calls == [(112, 48, 64), (112, 64, 48), (48, 64, 112)]
    ref_dx, ref_dw = torch.autograd.grad(F.linear(x, w), (x, w), g)
    for actual, expected in ((y, F.linear(x, w)), (dx, ref_dx), (dw, ref_dw)):
        assert (actual.float() - expected.float()).norm() / expected.float().norm() < 0.1


def test_the_split_backward_quantizes_at_the_whole_abs_maxes(monkeypatch):
    """A backward that replayed the forward's rest-of-the-channels scale would clip the outlier channels to 448."""
    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    _scaled_mm.calls = []
    rng = torch.Generator().manual_seed(3)
    x, w = _outlier_inputs(32, contraction=64, cols=48, outliers=(5,))
    x = (x.float() + 0.01 * torch.randn(32, 64, generator=rng)).bfloat16().requires_grad_()
    w = w.requires_grad_()
    g = torch.randn(32, 48, generator=rng, dtype=torch.bfloat16)
    y = fp8_linear._FP8LinearFunction.apply(x, w, _state(x), True, False, 0.01)
    dx, dw = torch.autograd.grad(y, (x, w), g)
    assert [call[1:] for call in _scaled_mm.calls] == [(48, 64), (64, 48), (48, 64)] or len(_scaled_mm.calls) == 3
    ref_dx, ref_dw = torch.autograd.grad(F.linear(x, w), (x, w), g)
    for actual, expected in ((dx, ref_dx), (dw, ref_dw)):
        assert (actual.float() - expected.float()).norm() / expected.float().norm() < 0.1


def test_the_split_cuts_the_forward_error_of_an_outlier_heavy_input(monkeypatch):
    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    rng = torch.Generator().manual_seed(9)
    x = torch.randn(256, 512, generator=rng)
    x[:, [7, 300]] *= 400.0
    w = torch.randn(128, 512, generator=rng)
    x, w = x.bfloat16(), w.bfloat16()
    reference = F.linear(x, w).float()

    def error(out):
        return float((out.float() - reference).norm() / reference.norm())

    split, _, _ = fp8_linear._split_matmul(x, w, 0.01)
    plain = fp8_linear._FP8LinearFunction.apply(x, w, _state(x), False)
    assert error(split) < 0.6 * error(plain)


@pytest.mark.parametrize(
    ("contraction", "share", "expected"),
    [(2560, 0.01, 32), (4096, 0.01, 48), (9728, 0.01, 104), (16, 0.01, 8), (8, 0.5, 7)],
)
def test_the_exact_channel_count_is_a_share_with_a_floor_and_a_granule(contraction, share, expected):
    assert fp8_linear.outlier_channels(contraction, share) == expected


def test_a_split_projection_is_priced_above_the_same_projection_without_it():
    plain = fp8_linear._cost_wins(2048, 2560, 9728, True)
    assert plain and not fp8_linear._cost_wins(2048, 2560, 9728, True, outlier_share=0.5)
    assert fp8_linear._cost_wins(16384, 2560, 9728, True, outlier_share=0.01)
    assert fp8_linear._forward_bytes(4096, 2560, 9728, outlier_share=0.01) > fp8_linear._forward_bytes(
        4096, 2560, 9728
    )


def test_a_projection_that_splits_is_never_handed_a_producer_operand(monkeypatch):
    monkeypatch.setattr(fp8_linear, "fused_casts", lambda t: True)
    monkeypatch.setattr(fp8_linear, "eligible", lambda *args, **kwargs: True)
    like = torch.randn(6, 8, dtype=torch.bfloat16)
    linears = []
    for share in (0.0, 0.01):
        linear = nn.Linear(8, 12, bias=False)
        fp8_linear.FP8Linear.convert_(linear, fp8_backward=True, outlier_share=share)
        linear.__dict__["_fp8_state"] = _state(like)
        linear.__dict__["_fp8_state"].activation.primed = True
        linears.append(linear)
    assert fp8_linear.operand_scale(linears[:1], 6, 8, like) is not None
    assert fp8_linear.operand_scale(linears[1:], 6, 8, like) is None
    assert fp8_linear.grad_operand_scale(linears[1:]) is None


@pytest.mark.parametrize(
    ("contraction", "expected"),
    [
        (1, 0),
        (2, 1),
        (4, 3),
        (5, 4),
        (8, 7),
        (9, 8),
        (16, 8),
        (17, 8),
        (100, 8),
        (800, 8),
        (801, 16),
        (1601, 24),
        (2560, 32),
        (9728, 104),
    ],
)
def test_the_exact_channel_count_at_the_edges_of_small_widths(contraction, expected):
    """At least four channels, a multiple of eight above that, a share of the width past 800, and always one channel
    left for FP8 however narrow the projection is."""
    count = fp8_linear.outlier_channels(contraction, 0.01)
    assert count == expected
    assert count < contraction or contraction == 0
    assert count >= min(4, contraction - 1)


@pytest.mark.parametrize("contraction", [1, 2, 5, 9])
def test_a_projection_too_narrow_to_split_still_returns_the_fp8_product(monkeypatch, contraction):
    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    rng = torch.Generator().manual_seed(contraction)
    x = torch.randn(12, contraction, generator=rng).bfloat16()
    w = torch.randn(6, contraction, generator=rng).bfloat16()
    out, _, _ = fp8_linear._split_matmul(x, w, 0.01)
    reference = F.linear(x, w).float()
    assert out.shape == reference.shape
    assert (out.float() - reference).norm() / reference.norm() < 0.06


@pytest.mark.parametrize("rows", [7, 15, 16, 17, 33, 100])
@pytest.mark.parametrize(("contraction", "cols"), [(48, 24), (96, 40), (800, 16), (801, 8)])
def test_the_split_stays_within_the_fp8_error_of_the_bf16_linear(monkeypatch, rows, contraction, cols):
    """Forward and both gradients, at row counts that are not a multiple of sixteen and widths around the edge where
    the exact share leaves its floor."""
    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    rng = torch.Generator().manual_seed(rows * 1000 + contraction)
    x = torch.randn(rows, contraction, generator=rng).bfloat16()
    x[:, 3] *= 60.0
    x = x.requires_grad_()
    w = torch.randn(cols, contraction, generator=rng).bfloat16().requires_grad_()
    g = torch.randn(rows, cols, generator=rng).bfloat16()
    y = fp8_linear._FP8LinearFunction.apply(x, w, _state(x), True, False, 0.01)
    dx, dw = torch.autograd.grad(y, (x, w), g)
    reference = F.linear(x, w)
    ref_dx, ref_dw = torch.autograd.grad(reference, (x, w), g)
    for actual, expected, bound in ((y, reference, 0.05), (dx, ref_dx, 0.12), (dw, ref_dw, 0.12)):
        assert actual.dtype == torch.bfloat16 and actual.shape == expected.shape
        assert (actual.float() - expected.float()).norm() / expected.float().norm() < bound


def test_the_split_reads_no_scalar_to_the_host(monkeypatch):
    """A captured step cannot synchronize: no op of the split may read a value to the host or return a shape that
    depends on one."""
    seen = []

    class Record(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            seen.append(func.overloadpacket.__name__)
            return func(*args, **(kwargs or {}))

    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    x, w = _outlier_inputs(32, contraction=64, outliers=(5, 40))
    x.requires_grad_()
    with Record():
        out = fp8_linear._FP8LinearFunction.apply(x, w, _state(x), True, False, 0.01)
    assert out.shape == (32, 8)
    assert {"topk", "index_select", "index_fill_", "addmm_"} <= set(seen)
    host_reads = {"_local_scalar_dense", "item", "nonzero", "equal", "is_nonzero", "masked_select", "unique"}
    assert not host_reads & set(seen)


def test_the_split_forward_is_deterministic_and_does_not_depend_on_the_row_order(monkeypatch):
    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    rng = torch.Generator().manual_seed(21)
    x = torch.randn(48, 128, generator=rng)
    x[:, [9, 70]] *= 90.0
    x = x.bfloat16()
    w = torch.randn(32, 128, generator=rng).bfloat16()
    first, _, _ = fp8_linear._split_matmul(x, w, 0.01)
    again, _, _ = fp8_linear._split_matmul(x, w, 0.01)
    assert torch.equal(first, again)
    order = torch.randperm(48, generator=rng)
    shuffled, _, _ = fp8_linear._split_matmul(x[order], w, 0.01)
    assert torch.equal(shuffled, first[order])


def test_a_split_call_neither_reads_nor_moves_the_delayed_scale(monkeypatch):
    """The split casts at the call's own abs-maxes, so a captured step has no delayed state to carry across replays."""
    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    monkeypatch.setattr(fp8_linear, "_capturing", lambda: True)
    x, w = _outlier_inputs(32, contraction=64, outliers=(5,))
    state = _state(x)
    before = (state.activation.amax.clone(), state.activation.next_amax.clone())
    fp8_linear._FP8LinearFunction.apply(x, w, state, True, False, 0.01)
    assert torch.equal(state.activation.amax, before[0]) and torch.equal(state.activation.next_amax, before[1])


def test_a_rejected_split_call_declines_to_the_bf16_linear_and_its_gradients(monkeypatch):
    def refuse(*args, **kwargs):
        raise RuntimeError("CUBLAS_STATUS_NOT_SUPPORTED")

    monkeypatch.setattr(torch, "_scaled_mm", refuse)
    rng = torch.Generator().manual_seed(4)
    x = torch.randn(20, 64, generator=rng).bfloat16().requires_grad_()
    w = torch.randn(16, 64, generator=rng).bfloat16().requires_grad_()
    g = torch.randn(20, 16, generator=rng).bfloat16()
    y = fp8_linear._FP8LinearFunction.apply(x, w, _state(x), True, False, 0.01)
    dx, dw = torch.autograd.grad(y, (x, w), g)
    reference = F.linear(x, w)
    ref_dx, ref_dw = torch.autograd.grad(reference, (x, w), g)
    for actual, expected in ((y, reference), (dx, ref_dx), (dw, ref_dw)):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _delayed_state(x, width):
    state = _state(x)
    state.split_columns = torch.zeros(2, width)
    return state


def _distinct(rows, contraction=64, outliers=(5, 40), seed=0):
    """The outlier inputs with every channel's score its own: ``topk`` breaks a tie either way on a device, so a test
    that compares the delayed choice with the exact one needs none. Retries the noise until no two scores are equal."""
    x, w = _outlier_inputs(rows, contraction=contraction, outliers=outliers)
    for attempt in range(100):
        rng = torch.Generator().manual_seed(seed + 1000 * attempt)
        columns = torch.arange(contraction)
        noisy = (x.float() * (1 + 0.03 * columns) + 0.01 * torch.randn(x.shape, generator=rng)).bfloat16()
        scaled = (w.float() * (1 + 0.017 * torch.randperm(contraction, generator=rng))).bfloat16()
        scores = noisy.abs().amax(dim=0).float() * scaled.abs().amax(dim=0).float()
        if scores.unique().numel() == contraction:
            return noisy, scaled
    raise AssertionError("no tie free noise found")


def test_the_first_call_of_a_delayed_split_is_the_exact_split_bit_for_bit_and_measures_the_columns(monkeypatch):
    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    x, w = _distinct(32, seed=1)
    state = _delayed_state(x, 64)
    delayed = fp8_linear._FP8LinearFunction.apply(x, w, state, False, False, 0.01)
    exact = fp8_linear._FP8LinearFunction.apply(x, w, _state(x), False, False, 0.01)
    assert torch.equal(delayed, exact)
    assert state.split_primed
    assert torch.equal(state.split_columns[0], x.abs().amax(dim=0).float())
    assert torch.equal(state.split_columns[1], w.abs().amax(dim=0).float())


def test_a_second_call_on_the_same_operands_is_the_exact_split_again(monkeypatch):
    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    x, w = _distinct(32, seed=2)
    state = _delayed_state(x, 64)
    outputs = [fp8_linear._FP8LinearFunction.apply(x, w, state, False, False, 0.01) for _ in range(3)]
    exact = fp8_linear._FP8LinearFunction.apply(x, w, _state(x), False, False, 0.01)
    assert all(torch.equal(out, exact) for out in outputs)
    assert torch.equal(state.split_columns[0], x.abs().amax(dim=0).float())


def test_a_second_call_multiplies_the_channels_the_first_call_measured(monkeypatch):
    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    chosen = []
    real = fp8_linear.cast_split

    def record(x, amax, slots, index, colmax):
        chosen.append(sorted(index.tolist()))
        return real(x, amax, slots, index, colmax)

    monkeypatch.setattr(fp8_linear, "cast_split", record)
    first, w = _distinct(32, outliers=(5,), seed=3)
    second, _ = _distinct(32, outliers=(40,), seed=3)
    state = _delayed_state(first, 64)
    fp8_linear._FP8LinearFunction.apply(first, w, state, False, False, 0.01)
    fp8_linear._FP8LinearFunction.apply(second, w, state, False, False, 0.01)
    fp8_linear._FP8LinearFunction.apply(second, w, state, False, False, 0.01)
    assert chosen[0] == chosen[1] and 5 in chosen[0] and 40 not in chosen[0]
    assert 40 in chosen[2], "the third call chooses from what the second measured"
    # the stale choice costs accuracy, never correctness: every channel set is an exact split
    reference = F.linear(second, w).float()
    stale = fp8_linear._FP8LinearFunction.apply(second, w, _delayed_state(first, 64), False, False, 0.01)
    assert (stale.float() - reference).norm() / reference.norm() < 0.2


def test_a_delayed_call_reads_no_column_of_its_own_operands_and_no_scalar_on_the_host(monkeypatch):
    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    x, w = _distinct(32, seed=5)
    state = _delayed_state(x, 64)
    fp8_linear._FP8LinearFunction.apply(x, w, state, False, False, 0.01)

    def refuse(*args, **kwargs):
        raise AssertionError("a delayed call chooses from the previous call's measurements")

    seen = []

    class Record(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            seen.append(func.overloadpacket.__name__)
            return func(*args, **(kwargs or {}))

    monkeypatch.setattr(fp8_linear, "column_amax", refuse)
    monkeypatch.setattr(torch.Tensor, "topk", refuse)
    with Record():
        fp8_linear._FP8LinearFunction.apply(x, w, state, True, False, 0.01)
    host_reads = {"_local_scalar_dense", "item", "nonzero", "equal", "is_nonzero", "masked_select", "unique", "topk"}
    assert not host_reads & set(seen)
    assert "addmm_" in seen and "sort" in seen


def test_a_delayed_forward_is_deterministic_and_keeps_its_state_at_one_address(monkeypatch):
    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    inputs = [_distinct(32, outliers=(c,), seed=c)[0] for c in (5, 40, 11, 5)]
    w = _distinct(32, outliers=(5,), seed=5)[1]
    runs = []
    for _ in range(2):
        state = _delayed_state(inputs[0], 64)
        address = state.split_columns.data_ptr()
        runs.append([fp8_linear._FP8LinearFunction.apply(x, w, state, False, False, 0.01) for x in inputs])
        assert state.split_columns.data_ptr() == address
    assert all(torch.equal(a, b) for a, b in zip(*runs, strict=True))


def test_a_capture_replays_the_same_state_and_never_primes_a_state_it_could_not_have_measured(monkeypatch):
    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    x, w = _distinct(32, seed=6)
    state = _delayed_state(x, 64)
    monkeypatch.setattr(fp8_linear, "_capturing", lambda: True)
    inside = fp8_linear._FP8LinearFunction.apply(x, w, state, False, False, 0.01)
    assert not state.split_primed and state.split_columns.any(), "an unprimed capture runs the exact call and records"
    monkeypatch.setattr(fp8_linear, "_capturing", lambda: False)
    fp8_linear._FP8LinearFunction.apply(x, w, state, False, False, 0.01)
    assert state.split_primed
    monkeypatch.setattr(fp8_linear, "_capturing", lambda: True)
    address = state.split_columns.data_ptr()
    replayed = fp8_linear._FP8LinearFunction.apply(x, w, state, False, False, 0.01)
    assert state.split_columns.data_ptr() == address and torch.equal(replayed, inside)


def test_the_delayed_backward_quantizes_at_the_whole_abs_maxes_it_measured(monkeypatch):
    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    rng = torch.Generator().manual_seed(3)
    x, w = _outlier_inputs(32, contraction=64, cols=48, outliers=(5,))
    x = (x.float() + 0.01 * torch.randn(32, 64, generator=rng)).bfloat16().requires_grad_()
    w = w.requires_grad_()
    g = torch.randn(32, 48, generator=rng, dtype=torch.bfloat16)
    state = _delayed_state(x, 64)
    fp8_linear._FP8LinearFunction.apply(x, w, state, True, False, 0.01)
    amaxes = []
    real = fp8_linear.cast_transposed
    monkeypatch.setattr(fp8_linear, "cast_transposed", lambda t, amax: amaxes.append(float(amax)) or real(t, amax))
    y = fp8_linear._FP8LinearFunction.apply(x, w, state, True, False, 0.01)
    dx, dw = torch.autograd.grad(y, (x, w), g)
    assert amaxes == [pytest.approx(float(w.detach().abs().amax())), pytest.approx(float(x.detach().abs().amax()))]
    ref_dx, ref_dw = torch.autograd.grad(F.linear(x, w), (x, w), g)
    for actual, expected in ((dx, ref_dx), (dw, ref_dw)):
        assert (actual.float() - expected.float()).norm() / expected.float().norm() < 0.1


def test_a_rejected_delayed_split_declines_to_the_bf16_linear_and_its_gradients(monkeypatch):
    rng = torch.Generator().manual_seed(4)
    x = torch.randn(20, 64, generator=rng).bfloat16().requires_grad_()
    w = torch.randn(16, 64, generator=rng).bfloat16().requires_grad_()
    g = torch.randn(20, 16, generator=rng).bfloat16()
    state = _delayed_state(x, 64)
    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    fp8_linear._FP8LinearFunction.apply(x, w, state, True, False, 0.01)

    def refuse(*args, **kwargs):
        raise RuntimeError("CUBLAS_STATUS_NOT_SUPPORTED")

    monkeypatch.setattr(torch, "_scaled_mm", refuse)
    y = fp8_linear._FP8LinearFunction.apply(x, w, state, True, False, 0.01)
    dx, dw = torch.autograd.grad(y, (x, w), g)
    reference = F.linear(x, w)
    ref_dx, ref_dw = torch.autograd.grad(reference, (x, w), g)
    for actual, expected in ((y, reference), (dx, ref_dx), (dw, ref_dw)):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_a_delayed_split_cuts_the_forward_error_of_an_outlier_heavy_input_like_the_exact_one(monkeypatch):
    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    rng = torch.Generator().manual_seed(9)
    x = torch.randn(256, 512, generator=rng)
    x[:, [7, 300]] *= 400.0
    w = torch.randn(128, 512, generator=rng)
    x, w = x.bfloat16(), w.bfloat16()
    reference = F.linear(x, w).float()

    def error(out):
        return float((out.float() - reference).norm() / reference.norm())

    state = _delayed_state(x, 512)
    first = fp8_linear._FP8LinearFunction.apply(x, w, state, False, False, 0.01)
    second = fp8_linear._FP8LinearFunction.apply(x, w, state, False, False, 0.01)
    plain = fp8_linear._FP8LinearFunction.apply(x, w, _state(x), False)
    assert torch.equal(first, second) and error(second) < 0.6 * error(plain)


def test_the_scales_of_a_delayed_projection_hold_its_columns_and_a_capture_cannot_create_them(monkeypatch):
    like = torch.randn(16, 64).bfloat16()
    linear = nn.Linear(64, 32, bias=False).bfloat16()
    fp8_linear.FP8Linear.convert_(linear, fp8_backward=True, outlier_share=0.01, outlier_delayed=True)
    monkeypatch.setattr(fp8_linear, "_capturing", lambda: True)
    assert linear._scales(like) is None
    monkeypatch.setattr(fp8_linear, "_capturing", lambda: False)
    state = linear._scales(like)
    assert state.split_columns.shape == (2, 64) and state.split_columns.dtype == torch.float32
    assert linear._scales(like).split_columns is state.split_columns
    plain = nn.Linear(64, 32, bias=False).bfloat16()
    fp8_linear.FP8Linear.convert_(plain, fp8_backward=True, outlier_share=0.01)
    assert plain._scales(like).split_columns is None


def test_a_delayed_split_is_priced_below_the_split_that_reads_its_own_operands():
    assert not fp8_linear._cost_wins(3200, 2560, 4096, True, outlier_share=0.0016)
    assert fp8_linear._cost_wins(3200, 2560, 4096, True, outlier_share=0.0016, outlier_delayed=True)
    assert fp8_linear._cost_wins(16384, 2560, 9728, True, outlier_share=0.0016, outlier_delayed=True)
    assert fp8_linear._cost_wins(3200, 2560, 4096, True)


@pytest.fixture
def warm_up(monkeypatch):
    """A stand-in card with the warm up flag on for one test, the flag off however the test ends: it is process wide,
    so the next test in this worker would run its projections in bf16."""
    monkeypatch.setattr(torch, "_scaled_mm", _scaled_mm)
    monkeypatch.setattr(fp8_linear, "fused_casts", lambda like: True)
    monkeypatch.setattr(fp8_linear, "_workspace_fits", lambda like, needed: True)
    monkeypatch.setattr(fp8_linear, "_cost_wins", lambda *args, **kwargs: True)
    monkeypatch.setattr(fp8_cast, "fused_casts", lambda x: False)
    _scaled_mm.calls = []
    fp8_linear.set_fp8_warmup(True)
    yield _scaled_mm.calls
    fp8_linear.set_fp8_warmup(False)


def test_the_warm_up_step_returns_the_bf16_linear_and_reaches_no_scaled_matmul(warm_up):
    """Step 1 has no delayed amax history to prime from, so the projection is the plain bf16 linear bit for bit; the
    same call after the warm up takes the FP8 GEMMs."""
    linear = nn.Linear(32, 64, bias=False).to(torch.bfloat16)
    x = torch.randn(64, 32, generator=torch.Generator().manual_seed(5)).to(torch.bfloat16)
    plain = x.as_subclass(torch.Tensor)
    fp8_linear.FP8Linear.convert_(linear, fp8_backward=True)
    out = linear(x.as_subclass(CudaLike))
    assert warm_up == []
    torch.testing.assert_close(out.as_subclass(torch.Tensor), F.linear(plain, linear.weight), rtol=0, atol=0)
    fp8_linear.set_fp8_warmup(False)
    armed = linear(x.as_subclass(CudaLike))
    assert warm_up, "the armed step runs the FP8 GEMMs through the scaled matmul"
    assert not torch.equal(armed.as_subclass(torch.Tensor), F.linear(plain, linear.weight))


def test_the_warm_up_step_dequantizes_an_emitted_operand_and_reaches_no_scaled_matmul(warm_up):
    """The operand path holds its channels in E4M3, so its bf16 step is the linear on the operand dequantized, the way a
    projection that declines the operand runs it."""
    linear = nn.Linear(32, 64, bias=False).to(torch.bfloat16)
    fp8_linear.FP8Linear.convert_(linear, fp8_backward=True)
    x = torch.randn(16, 32, generator=torch.Generator().manual_seed(6)).to(torch.bfloat16)
    row8, transposed, deq = fp8_linear.cast(x, x.abs().amax(), extended=True)
    operand = fp8_linear.FP8Operand(row8, transposed, deq, torch.empty_like(x))
    out = linear(operand)
    assert warm_up == []
    expected = F.linear((row8.float() * deq).to(torch.bfloat16), linear.weight)
    torch.testing.assert_close(out.float(), expected.float(), rtol=0, atol=0)


def test_the_warm_up_fixture_leaves_the_flag_off(request):
    """The fixture disarms it at teardown, which runs before this test's own finalizers: a test that dies with the flag
    on arms no later projection in bf16."""

    def assert_disarmed():
        assert not fp8_linear.fp8_warmup(), "the warm up flag outlived its test"

    request.addfinalizer(assert_disarmed)
    request.getfixturevalue("warm_up")
    assert fp8_linear.fp8_warmup(), "the fixture armed the flag"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
