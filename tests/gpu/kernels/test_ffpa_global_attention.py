#!/usr/bin/env python
"""The two attention kernels the entry ships, on one H200, in the configuration a judged launch runs them in: FFPA over
Gemma 4's 512-wide global layers against a per-document fp64 reference and against mem-efficient SDPA's own error, and
the windowed flash entry over the sliding layers with its switch on, which the pinned FlexAttention rows keep off.

One launch, about six minutes on one H200, with the isolated install in front:

``HALO_FFPA_TARGET=/tmp/ffpa/site HALO_SLIDING_FLASH=1 python tests/gpu/kernels/test_ffpa_global_attention.py``
"""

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


def _loss_and_grads(model, batch: dict):
    model.zero_grad(set_to_none=True)
    out = model(**batch, use_cache=False)
    out.loss.backward()
    return out.loss.detach(), {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}


def test_gemma4_packed_matches_sdpa_on_both_kernels(lengths: list[int]):
    """The sliding layers on the windowed flash entry and the global ones on FFPA, against the same weights on SDPA.
    Both arms run bf16, so the tolerances are the kernels' own arithmetic against each other: a wrong window, a swapped
    K and V or a missing document boundary moves an order of magnitude more than this."""
    name = register_flex_sliding_attention()
    torch.manual_seed(0)
    reference = _gemma4("sdpa").to(torch.bfloat16)
    candidate = _gemma4(name).to(torch.bfloat16)
    candidate.load_state_dict(reference.state_dict())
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

    assert len(windowed) == SLIDING_LAYERS, f"{len(windowed)} windowed flash calls, want {SLIDING_LAYERS}"
    assert len(ffpa) == GLOBAL_LAYERS, f"{len(ffpa)} FFPA calls, want {GLOBAL_LAYERS}"
    loss_error = fro_rel_err(loss, ref_loss)
    assert loss_error < 1e-2, f"the loss moved {loss_error:.2e}, past the kernels' own arithmetic"
    assert grads.keys() == ref_grads.keys()
    for key in ref_grads:
        gradient_error = fro_rel_err(grads[key], ref_grads[key])
        assert gradient_error < 5e-2, f"{key}: {gradient_error:.2e} against the 5e-2 band"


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
    record_check(checks, "ffpa_matches_fp64_no_worse_than_sdpa", test_ffpa_matches_fp64_no_worse_than_sdpa)
    for lengths in ([400, 90, 200], [700]):
        record_check(
            checks,
            f"gemma4_packed_matches_sdpa_on_both_kernels[{lengths}]",
            lambda: test_gemma4_packed_matches_sdpa_on_both_kernels(lengths),
        )
    record_check(checks, "the_warmup_reaches_both_kernels", test_the_warmup_reaches_both_kernels)
    return {"checks": checks}


if __name__ == "__main__":
    run()
