#!/usr/bin/env python
"""The two attention kernels the entry ships, on one H200, in the configuration a judged launch runs them in: FFPA over
Gemma 4's 512-wide global layers against a per-document fp64 reference and against mem-efficient SDPA's own error, and
the windowed flash entry over the sliding layers with its switch on, which the pinned FlexAttention rows keep off. The
whole model is then compared parameter by parameter, each gradient against a noise floor measured on the same weights
between two correct SDPA kernels, and the card's peak memory rides the result line.

One launch, about six minutes on one H200, with the isolated install in front:

``HALO_FFPA_TARGET=/tmp/ffpa/site HALO_SLIDING_FLASH=1 python tests/gpu/kernels/test_ffpa_global_attention.py``
"""

import contextlib
import os
from unittest.mock import patch

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import Gemma4ForCausalLM, Gemma4TextConfig

from halo.hardware import is_hopper_gpu
from halo.models.attention import sdpa_flex_sliding
from halo.models.attention.sdpa_flex_sliding import (
    ffpa_attention_enabled,
    load_ffpa_varlen_kernel,
    register_flex_sliding_attention,
    warm_flex_sliding_kernels,
)
from tests.common.attention_stubs import causal_attention
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import TINY_GEMMA4_WIDE_HEAD_CONFIG
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log
from tests.common.sliding_reference import fp64_documents_reference

# The entry's own default, stated so a launch cannot inherit the pinned rows' off switch.
os.environ.setdefault("HALO_SLIDING_FLASH", "1")

HEAD_DIM = 512
GROUP = 8  # Gemma 4's query heads per global KV head, the sharing the kernel's ``enable_gqa`` applies
SEQ = 3296
ROWS = [[1200, 700, 900, 496], [3200, 96]]
GEMMA4_LAYER_TYPES = ["sliding_attention", "full_attention"]
SLIDING_LAYERS = GEMMA4_LAYER_TYPES.count("sliding_attention")
GLOBAL_LAYERS = GEMMA4_LAYER_TYPES.count("full_attention")
VOCAB = TINY_GEMMA4_WIDE_HEAD_CONFIG["vocab_size"]
# The whole-model band: 1.5x the noise floor the same weights, batch and precision show between correct SDPA arms, plus
# a slack that keeps a parameter whose floor sits at the rounding bottom from being judged against a zero band. The
# floor is measured per parameter because the amplification is the tensor's, not the kernel's.
GRADIENT_BAND = 1.5
GRADIENT_SLACK = 1e-4


def _counting(function, calls: list):
    """Proof the path under test ran: a silent fallback reproduces the reference exactly."""

    def kernel(*args, **kwargs):
        calls.append(1)
        return function(*args, **kwargs)

    return kernel


def _rms_normed(*shape, generator) -> torch.Tensor:
    x = torch.randn(*shape, device="cuda", generator=generator)
    return (x * x.pow(2).mean(-1, keepdim=True).rsqrt()).bfloat16()


def _documents_mask(rows: list[list[int]]) -> torch.Tensor:
    """Each row's documents, causal inside each one and nothing across, as a training row packs them."""
    masks = []
    for lengths in rows:
        document = torch.cat([torch.full((n,), index) for index, n in enumerate(lengths)]).cuda()
        positions = torch.arange(document.numel(), device="cuda")
        masks.append((document[:, None] == document[None]) & (positions[None] <= positions[:, None]))
    return torch.stack(masks)[:, None]


def _errors(out, grads, expected, expected_grads) -> list[float]:
    return [
        fro_rel_err(out, expected),
        *(fro_rel_err(got, want) for got, want in zip(grads, expected_grads, strict=True)),
    ]


def test_ffpa_matches_fp64_no_worse_than_sdpa():
    """Within 1.5x mem-efficient SDPA's error against fp64, on the output and on dQ, dK and dV, over two rows whose
    document boundaries cross the batch. The call has to take FFPA, or this proves nothing about it."""
    assert is_hopper_gpu(), "FFPA's varlen kernel is measured on Hopper alone"
    assert ffpa_attention_enabled()
    installed = load_ffpa_varlen_kernel()
    assert installed is not None, "no FFPA to check: install it first (HALO_FFPA_TARGET, or ffpa_attn on the path)"

    scale = 1.0  # Gemma 4's RMS-normed heads carry no scale, so the module passes 1.0
    generator = torch.Generator(device="cuda").manual_seed(0)
    query = _rms_normed(2, GROUP, SEQ, HEAD_DIM, generator=generator).requires_grad_()
    key = _rms_normed(2, 1, SEQ, HEAD_DIM, generator=generator).requires_grad_()
    value = _rms_normed(2, 1, SEQ, HEAD_DIM, generator=generator).requires_grad_()
    grad = torch.randn(2, SEQ, GROUP, HEAD_DIM, device="cuda", generator=generator).bfloat16()
    mask = _documents_mask(ROWS)
    documents = sdpa_flex_sliding.causal_documents(mask)
    assert documents is not None, "premise: the mask is each row's own documents, causally"
    cu_seqlens, _ = documents

    expected, expected_grads = fp64_documents_reference(
        query, key, value, grad.transpose(1, 2), cu_seqlens.tolist(), scaling=scale
    )

    calls: list = []
    with patch.object(sdpa_flex_sliding, "load_ffpa_varlen_kernel", lambda: _counting(installed, calls)):
        out, _ = sdpa_flex_sliding.flex_sliding_attention(
            causal_attention(GROUP, 1, HEAD_DIM, scale), query, key, value, mask, scaling=scale
        )
    assert calls == [1], "the call must take FFPA"
    out.backward(grad)
    ffpa = _errors(out.detach().transpose(1, 2), (query.grad, key.grad, value.grad), expected, expected_grads)

    reference = [t.detach().clone().requires_grad_() for t in (query, key, value)]
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
        ref_out = torch.nn.functional.scaled_dot_product_attention(
            reference[0],
            reference[1].expand(-1, GROUP, -1, -1),
            reference[2].expand(-1, GROUP, -1, -1),
            attn_mask=mask,
            scale=scale,
        )
    # SDPA answers in the head-major layout of the reference and the kernel answers in the row's, so the cotangent is
    # transposed here rather than the output: read against the reference the two outputs must have the same shape.
    ref_out.backward(grad.transpose(1, 2))
    sdpa = _errors(ref_out, [t.grad for t in reference], expected, expected_grads)

    for label, got, floor in zip(("output", "dq", "dk", "dv"), ffpa, sdpa, strict=True):
        assert got <= 1.5 * floor + 1e-4, f"{label}: FFPA {got:.2e} against mem-efficient SDPA's {floor:.2e}"


def _gemma4(attn: str) -> Gemma4ForCausalLM:
    config = Gemma4TextConfig(**TINY_GEMMA4_WIDE_HEAD_CONFIG, layer_types=GEMMA4_LAYER_TYPES)
    config._attn_implementation = attn
    return Gemma4ForCausalLM(config).cuda()


def _packed(lengths: list[int]) -> dict:
    generator = torch.Generator().manual_seed(sum(lengths))
    ids = torch.randint(3, VOCAB, (1, sum(lengths)), generator=generator).cuda()
    position_ids = torch.cat([torch.arange(n) for n in lengths]).unsqueeze(0).cuda()
    return {"input_ids": ids, "position_ids": position_ids, "labels": ids}


def _loss_and_grads(model, batch: dict, backend: SDPBackend | None = None):
    """The loss and every parameter's gradient. ``backend`` pins the SDPA kernel, which is how the noise floor's second
    arm is made to differ from the reference in the attention arithmetic and in nothing else."""
    model.zero_grad(set_to_none=True)
    context = sdpa_kernel([backend]) if backend is not None else contextlib.nullcontext()
    with context:
        out = model(**batch, use_cache=False)
        out.loss.backward()
    return out.loss.detach(), {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}


def _gradient_errors(grads: dict, reference: dict) -> dict[str, float]:
    """Every parameter's gradient against the reference arm's own, as the norm of the difference over the norm of the
    reference gradient. Relative, because the tensors differ in scale by orders of magnitude, and per parameter, because
    how far a gradient moves under a fixed attention error is a property of that tensor: a tied embedding sums the input
    embedding's contribution and the output head's, and where those nearly cancel the relative error is amplified by the
    ratio the two contributions leave behind."""
    return {key: fro_rel_err(grads[key], reference[key]) for key in reference}


def _report(errors: dict[str, float], floor: dict[str, float]) -> None:
    """Every parameter, worst first, with the floor it is judged against. A loop that stops at the first miss cannot
    tell one tensor's rounding from a structural difference in any tensor after it."""
    log(f"  {len(errors)} parameter gradients, worst first: error, noise floor, ratio")
    for key in sorted(errors, key=errors.__getitem__, reverse=True):
        log(f"    {errors[key]:.3e}  floor {floor[key]:.3e}  {errors[key] / floor[key]:6.2f}x  {key}")


def test_gemma4_packed_matches_sdpa_on_both_kernels(lengths: list[int], metrics: dict):
    """The sliding layers on the windowed flash entry and the global ones on FFPA, against the same weights on SDPA.

    Both arms run bf16, so one absolute band is the wrong yardstick for every parameter: the tensors differ in scale, and
    a tied embedding sums the input embedding's gradient contribution with the output head's, so a near cancellation
    inside that tensor amplifies whatever the attention's arithmetic differs by. The band is therefore measured rather
    than chosen, on the same weights, batch and precision. Two comparisons of numerically different but correct arms
    set it: SDPA's default kernel against SDPA's math kernel, and SDPA's default kernel against transformers' eager
    attention, which is matmul, an fp32 softmax and a cast back to bf16. Each parameter takes the wider of the two as its
    floor, because a single pair is a sample of the spread between correct arms and not its bound: a rehearsal of this
    config in bf16 puts the eager arm 2.6x to 3.0x above the math pair, so a band from the math pair alone would reject
    an arm that is known correct. FFPA has to land within 1.5x of its parameter's floor, and every parameter is compared
    and reported, so a miss anywhere is a number and not a stopped loop."""
    name = register_flex_sliding_attention()
    torch.manual_seed(0)
    reference = _gemma4("sdpa").to(torch.bfloat16)
    candidate = _gemma4(name).to(torch.bfloat16)
    candidate.load_state_dict(reference.state_dict())
    floor_arms = [_gemma4("sdpa").to(torch.bfloat16), _gemma4("eager").to(torch.bfloat16)]
    for model in floor_arms:
        model.load_state_dict(reference.state_dict())
    batch = _packed(lengths)

    windowed: list = []
    ffpa: list = []
    with (
        patch.object(
            sdpa_flex_sliding,
            "_windowed_flash_attention",
            _counting(sdpa_flex_sliding._windowed_flash_attention, windowed),
        ),
        patch.object(sdpa_flex_sliding, "load_ffpa_varlen_kernel", lambda: _counting(load_ffpa_varlen_kernel(), ffpa)),
    ):
        loss, grads = _loss_and_grads(candidate, batch)
    ref_loss, ref_grads = _loss_and_grads(reference, batch)
    # The floor's arms: the same weights and the same batch, the attention on kernels that are correct and numerically
    # different from the reference's.
    math_loss, math_grads = _loss_and_grads(floor_arms[0], batch, SDPBackend.MATH)
    eager_loss, eager_grads = _loss_and_grads(floor_arms[1], batch)

    assert len(windowed) == SLIDING_LAYERS, f"{len(windowed)} windowed flash calls, want {SLIDING_LAYERS}"
    assert len(ffpa) == GLOBAL_LAYERS, f"{len(ffpa)} FFPA calls, want {GLOBAL_LAYERS}"
    assert grads.keys() == ref_grads.keys() == math_grads.keys() == eager_grads.keys()
    loss_error = fro_rel_err(loss, ref_loss)
    assert loss_error < 1e-2, f"the loss moved {loss_error:.2e}, past the kernels' own arithmetic"
    math_floor = _gradient_errors(math_grads, ref_grads)
    eager_floor = _gradient_errors(eager_grads, ref_grads)
    floor = {key: max(math_floor[key], eager_floor[key]) for key in math_floor}
    assert max(floor.values()) > 0.0, (
        "both floor arms reproduced the reference bit for bit, so all three took the same kernel and this shape has no "
        "yardstick: every parameter's band would be zero"
    )
    errors = _gradient_errors(grads, ref_grads)
    worst = max(errors, key=errors.__getitem__)
    embed = "model.embed_tokens.weight"
    label = "x".join(str(n) for n in lengths)
    log(
        f"  [{label}] loss {loss_error:.2e}; floor arms: math loss {fro_rel_err(math_loss, ref_loss):.2e} at "
        f"{max(math_floor.values()):.2e} worst gradient, eager loss {fro_rel_err(eager_loss, ref_loss):.2e} at "
        f"{max(eager_floor.values()):.2e}"
    )
    log(
        f"  [{label}] worst gradient {errors[worst]:.2e} on {worst} against its floor of {floor[worst]:.2e}; "
        f"{embed} {errors[embed]:.2e} against {floor[embed]:.2e}"
    )
    _report(errors, floor)
    metrics.update(
        {
            f"{label}_loss_rel_err": round(loss_error, 8),
            f"{label}_floor_math_max": round(max(math_floor.values()), 8),
            f"{label}_floor_eager_max": round(max(eager_floor.values()), 8),
            f"{label}_floor_embed": round(floor[embed], 8),
            f"{label}_max_grad_rel_err": round(errors[worst], 8),
            f"{label}_max_grad_floor": round(floor[worst], 8),
            f"{label}_max_grad_over_floor": round(errors[worst] / floor[worst], 3),
            f"{label}_embed_grad_rel_err": round(errors[embed], 8),
            f"{label}_embed_over_floor": round(errors[embed] / floor[embed], 3),
        }
    )
    missed = {
        key: errors[key]
        for key in sorted(errors, key=errors.__getitem__, reverse=True)
        if errors[key] > GRADIENT_BAND * floor[key] + GRADIENT_SLACK
    }
    assert not missed, "; ".join(
        f"{key}: {value:.2e} against a floor of {floor[key]:.2e}" for key, value in missed.items()
    )


def test_the_warmup_reaches_both_kernels():
    """One training call and one forward-only call per eligible layer, before the first step: FFPA's cache is in process
    only, so every launch that skips this compiles inside step 1 on all eight ranks."""
    torch.manual_seed(0)
    model = _gemma4(register_flex_sliding_attention()).to(torch.bfloat16)
    windowed: list = []
    ffpa: list = []
    with (
        patch.object(
            sdpa_flex_sliding,
            "_windowed_flash_attention",
            _counting(sdpa_flex_sliding._windowed_flash_attention, windowed),
        ),
        patch.object(sdpa_flex_sliding, "load_ffpa_varlen_kernel", lambda: _counting(load_ffpa_varlen_kernel(), ffpa)),
    ):
        warm_flex_sliding_kernels(model, dtype=torch.bfloat16)
    assert len(ffpa) == 2 * GLOBAL_LAYERS, f"{len(ffpa)} FFPA warm-up calls, want {2 * GLOBAL_LAYERS}"
    assert len(windowed) == 2 * SLIDING_LAYERS, f"{len(windowed)} windowed warm-up calls, want {2 * SLIDING_LAYERS}"


@gpu_test_main(exact_world_size=1, prefix="ffpa_global_attention")
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    metrics: dict = {}
    record_check(checks, "ffpa_matches_fp64_no_worse_than_sdpa", test_ffpa_matches_fp64_no_worse_than_sdpa)
    for lengths in ([400, 90, 200], [700]):
        record_check(
            checks,
            f"gemma4_packed_matches_sdpa_on_both_kernels[{lengths}]",
            lambda: test_gemma4_packed_matches_sdpa_on_both_kernels(lengths, metrics),
        )
    record_check(checks, "the_warmup_reaches_both_kernels", test_the_warmup_reaches_both_kernels)
    # The card's peak, measured here because this body trains no step the driver could sample: the heartbeat caught
    # gpu_mem_max_mib=0 on a run this short, so the numbers ride the result line instead.
    allocated, reserved = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
    log(f"GPU peak memory: {allocated / 2**20:.1f} MiB allocated, {reserved / 2**20:.1f} MiB reserved")
    metrics.update(
        {
            "gpu_peak_allocated_mib": round(allocated / 2**20, 1),
            "gpu_peak_reserved_mib": round(reserved / 2**20, 1),
            "gpu_peak_allocated_gib": round(allocated / 2**30, 3),
            "gpu_peak_reserved_gib": round(reserved / 2**30, 3),
        }
    )
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
