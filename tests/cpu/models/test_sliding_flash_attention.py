"""The windowed sliding layers take the flash varlen entry with the window as their left extent, resolved off each
layer's own geometry, and read exactly the keys their FlexAttention mask allows: each query back ``window`` keys within
its own document, on a packed row. Global layers keep their path.
"""

import logging
import os
from contextlib import ExitStack
from unittest.mock import patch

import pytest
import torch
from torch.nn.attention import flex_attention as flex_attention_module
from torch.nn.attention.flex_attention import flex_attention
from transformers import Gemma4ForCausalLM, Gemma4TextConfig
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.models.attention import sdpa_flex_sliding
from halo.models.attention.layout import attention_call, resolve_head_dim
from halo.models.attention.sdpa_flex_sliding import (
    SDPA_FLEX_SLIDING,
    _windowed_flash_attention,
    register_flex_sliding_attention,
    warm_flex_sliding_kernels,
    window_documents,
    windowed_flash_calls,
)
from halo.models.attention.selection import has_head_dim_beyond_flash, layer_widths_fit_flash
from tests.common.attention_stubs import causal_attention
from tests.common.fake_cuda import CudaLike, windowed_varlen_flash
from tests.common.flex_sliding import flex_sliding_on_cpu, no_device_check
from tests.common.numerics import fro_rel_err
from tests.common.tiny_models import TINY_GEMMA4_TEXT_FLEX_FAMILY, tiny_family_model

# (documents, window) of a packed row: an uneven packing, one document, and a document shorter than the window.
WINDOWED_ROWS = [([64, 40, 30], 16), ([300], 64), ([20, 4, 17], 16)]
TOLERANCE = 2e-2  # bf16 round-off; a wrong window or a leaked document moves the output by O(1)


def _documents(lengths: list[int], pad: int = 0) -> torch.Tensor:
    """A packed row's document-causal ``[Q, K]`` mask; a padded tail attends nothing and is never attended."""
    document = torch.cat([torch.full((n,), i) for i, n in enumerate(lengths)] + [torch.full((pad,), -1)])
    positions = torch.arange(document.numel())
    real = document >= 0
    return (document[:, None] == document[None]) & (positions[None] <= positions[:, None]) & real[:, None] & real


def _windowed(lengths: list[int], window: int, pad: int = 0) -> torch.Tensor:
    """The sliding mask: document-causal within ``window - 1`` keys behind each query."""
    positions = torch.arange(sum(lengths) + pad)
    return _documents(lengths, pad) & (positions[:, None] - positions[None] < window)


def _allowed_from_offsets(cu_seqlens: torch.Tensor, lengths: list[int], window: int) -> torch.Tensor:
    """The mask a kernel reading only ``cu_seqlens`` and the window would attend, as one ``[Q, K]`` grid."""
    seq = sum(lengths)
    allowed = torch.zeros(seq, seq, dtype=torch.bool)
    for begin, length in zip(cu_seqlens.tolist()[:-1], lengths, strict=True):
        positions = torch.arange(length)
        allowed[begin : begin + length, begin : begin + length] = (positions[None] <= positions[:, None]) & (
            positions[:, None] - positions[None] < window
        )
    assert int(cu_seqlens[-1]) == seq
    return allowed


def _fp64_windowed(query, key, value, lengths: list[int], window: int, scale: float) -> torch.Tensor:
    """Per-document attention in fp64, the window and the document boundary written as index arithmetic."""
    heads = query.shape[1]
    group = heads // key.shape[1]
    pieces, start = [], 0
    for length in lengths:
        positions = torch.arange(length)
        allowed = (positions[None] <= positions[:, None]) & (positions[:, None] - positions[None] < window)
        stop = start + length
        keys = key[:, :, start:stop].double().repeat_interleave(group, dim=1)
        scores = query[:, :, start:stop].double() @ keys.transpose(-1, -2) * scale
        probs = torch.softmax(scores.masked_fill(~allowed, float("-inf")), dim=-1)
        values = value[:, :, start:stop].double().repeat_interleave(group, dim=1)
        pieces.append((probs @ values).transpose(1, 2))
        start = stop
    return torch.cat(pieces, dim=1)


def _tensors(lengths: list[int], window: int, *, dtype=torch.bfloat16, cuda_like: bool = True):
    """``query``/``key``/``value`` as a module hands them over, ``[1, heads, S, head_dim]``, and the sliding mask."""
    torch.manual_seed(0)
    made = [
        torch.randn(1, 4, sum(lengths), 32),
        torch.randn(1, 2, sum(lengths), 32),
        torch.randn(1, 2, sum(lengths), 32),
    ]
    tensors = [t.to(dtype).requires_grad_() for t in made]
    if cuda_like:
        tensors = [t.as_subclass(CudaLike) for t in tensors]
    # The CUDA stand-in is an alias of the leaf that holds ``requires_grad``, so autograd fills the leaf's grad.
    for tensor in tensors:
        tensor.retain_grad()
    return tensors, _windowed(lengths, window)[None, None]


def _recording(calls: list):
    def kernel(query, key, value, cu_seqlens_q, cu_seqlens_k, max_q, max_k, **kwargs):
        calls.append(
            {
                "cu_seqlens": cu_seqlens_q.as_subclass(torch.Tensor).tolist(),
                "window_size": kwargs.get("window_size"),
                "causal": kwargs.get("causal"),
                "softmax_scale": kwargs.get("softmax_scale"),
                "heads": (query.shape[1], key.shape[1]),
            }
        )
        return windowed_varlen_flash(query, key, value, cu_seqlens_q, cu_seqlens_k, max_q, max_k, **kwargs)

    return kernel


def test_the_limit_is_read_per_layer_not_once_for_the_model():
    """Gemma 4's sliding layers are 256 wide where its global layers are 512: the model-level check still redirects the
    model, and only the sliding layer's own widths reach the flash limit."""
    config = Gemma4TextConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        sliding_window=16,
        layer_types=["sliding_attention", "full_attention"],
        global_head_dim=512,
        num_global_key_value_heads=2,
    )
    torch.manual_seed(0)
    calls = [call for call in map(attention_call, Gemma4ForCausalLM(config).modules()) if call is not None]
    sliding, global_ = next(call for call in calls if call.window), next(call for call in calls if not call.window)
    assert resolve_head_dim(config) == 512 and has_head_dim_beyond_flash(config)
    assert layer_widths_fit_flash(sliding.head_dim, sliding.v_head_dim)
    assert not layer_widths_fit_flash(global_.head_dim, global_.v_head_dim)


@pytest.mark.parametrize(("lengths", "window"), WINDOWED_ROWS)
def test_window_documents_reads_the_masks_own_offsets(lengths, window):
    """``cu_seqlens`` is each document's first token, and the offsets and the window reproduce the mask exactly."""
    cu_seqlens = window_documents(_windowed(lengths, window)[None, None], window)
    assert cu_seqlens.dtype == torch.int32
    assert cu_seqlens.tolist() == [0, *torch.tensor(lengths).cumsum(0).tolist()]
    assert torch.equal(_allowed_from_offsets(cu_seqlens, lengths, window), _windowed(lengths, window))


def test_one_row_off_the_window_takes_the_batch_off():
    """A row whose queries read keys the offsets cannot express leaves the whole call to the present path."""
    packed = _windowed([50, 30], 16)
    wider = _windowed([80], 40)
    assert window_documents(packed[None, None], 16) is not None
    assert window_documents(torch.stack([packed, packed])[:, None], 16) is not None
    assert window_documents(torch.stack([packed, wider])[:, None], 16) is None  # a window of 40 on a shared mask
    assert window_documents(torch.stack([wider, packed])[:, None], 16) is None


@pytest.mark.parametrize(
    "mask",
    [
        _documents([200, 100]),
        _windowed([200, 100], 64, pad=20),
        _windowed([200, 100], 64) & (torch.arange(300)[:, None] <= torch.arange(300)[None] + 10),
    ],
    ids=["no-window", "padded-tail", "no-documents"],
)
def test_masks_that_are_not_the_window_have_no_documents(mask):
    """A full causal mask, a padded row and a window without document boundaries all keep the present path."""
    assert window_documents(mask[None, None], 64) is None


def test_a_hole_in_the_window_has_no_documents():
    """A query whose keys are two runs is not a window, so the flash entry would read the wrong key set."""
    mask = _windowed([300, 100], 64)
    mask[150, 130:135] = False
    assert window_documents(mask[None, None], 64) is None


def test_the_documents_are_built_once_per_mask_and_window():
    mask = _windowed([100, 40], 16)[None, None]
    first = window_documents(mask, 16)
    assert window_documents(mask, 16) is first
    assert window_documents(mask, 8) is not first  # a narrower window is a different mask


def test_the_windowed_flash_entry_reproduces_the_fp64_reference():
    """The registered function hands the flash kernel the row's document offsets and the window as its left extent on a
    causal call, and its output and both input gradients match per-document fp64 attention."""
    lengths, window = WINDOWED_ROWS[0]
    module, calls = causal_attention(4, 2, 32, sliding_window=window), []
    (query, key, value), mask = _tensors(lengths, window)
    grad = torch.randn(1, sum(lengths), 4, 32, dtype=torch.bfloat16)
    with patch.object(sdpa_flex_sliding, "_window_flash_kernel", lambda: _recording(calls)):
        out, _ = flex_sliding_on_cpu(module, query, key, value, mask, scaling=1.0, sliding_window=window)
    out.backward(grad)
    assert calls == [
        {
            "cu_seqlens": [0, *torch.tensor(lengths).cumsum(0).tolist()],
            "window_size": (window - 1, 0),
            "causal": True,
            "softmax_scale": 1.0,
            "heads": (4, 2),
        }
    ]
    plain = [t.as_subclass(torch.Tensor).detach().double().requires_grad_(True) for t in (query, key, value)]
    expected = _fp64_windowed(*plain, lengths, window, scale=1.0)
    expected.backward(grad.double())
    assert fro_rel_err(out, expected) < TOLERANCE
    for got, want in zip((query.grad, key.grad, value.grad), (t.grad for t in plain), strict=True):
        assert fro_rel_err(got, want) < TOLERANCE


def _serves(query, key, value, mask, window, *, kernel=windowed_varlen_flash, env=None, deterministic=False):
    """``_windowed_flash_serves`` with the flash build and the switches a case asks for."""
    with (
        patch.object(sdpa_flex_sliding, "_window_flash_kernel", lambda: kernel),
        patch.dict(os.environ, env or {}),
        patch.object(sdpa_flex_sliding, "sliding_flash_enabled", lambda: not (env or {}).get("HALO_SLIDING_FLASH")),
    ):
        torch.use_deterministic_algorithms(deterministic)
        try:
            return sdpa_flex_sliding._windowed_flash_serves(query, key, value, mask, window)
        finally:
            torch.use_deterministic_algorithms(False)


def test_the_dispatch_takes_a_windowed_half_precision_call():
    lengths, window = [64, 40], 16
    (query, key, value), mask = _tensors(lengths, window, cuda_like=False)
    assert _serves(query, key, value, mask, window) is not None


@pytest.mark.parametrize(
    "case",
    ["wide-heads", "float32", "within-window", "no-window", "full-mask", "no-kernel", "deterministic", "switched-off"],
)
def test_the_dispatch_refuses_a_call_flash_cannot_take(case):
    """Every refusal keeps the present path rather than running a kernel that reads a different key set."""
    lengths, window = [64, 40], 16
    (query, key, value), mask = _tensors(lengths, window, cuda_like=False)
    kwargs = {"kernel": windowed_varlen_flash}
    if case == "wide-heads":
        query = torch.zeros(1, 4, sum(lengths), 512)
        key, value = torch.zeros(1, 2, sum(lengths), 512), torch.zeros(1, 2, sum(lengths), 512)
    elif case == "float32":
        query, key, value = query.float(), key.float(), value.float()
    elif case == "within-window":
        query, key, value = (t[:, :, :window] for t in (query, key, value))
        mask = _windowed([window], window)[None, None]
    elif case == "no-window":
        mask = _documents(lengths)[None, None]
    elif case == "full-mask":
        mask = None
    elif case == "no-kernel":
        kwargs["kernel"] = None
    elif case == "deterministic":
        kwargs["deterministic"] = True
    else:
        kwargs["env"] = {"HALO_SLIDING_FLASH": "0"}
    assert _serves(query, key, value, mask, window, **kwargs) is None


def test_the_switch_takes_the_windowed_layers_back_to_flex():
    lengths, window = WINDOWED_ROWS[0]
    (query, key, value), mask = _tensors(lengths, window, cuda_like=False)
    assert sdpa_flex_sliding.sliding_flash_enabled()
    with patch.dict(os.environ, {"HALO_SLIDING_FLASH": "0"}):
        assert not sdpa_flex_sliding.sliding_flash_enabled()


def _uncompiled(calls: list):
    def kernel(query, key, value, *, block_mask, **kwargs):
        calls.append(1)
        return flex_attention(
            *(t.as_subclass(torch.Tensor) for t in (query, key, value)), block_mask=block_mask, **kwargs
        )

    return kernel


def _logits_and_grads(model, ids, position_ids):
    model.zero_grad(set_to_none=True)
    out = model(input_ids=ids, position_ids=position_ids, use_cache=False)
    out.logits.float().pow(2).mean().backward()
    grads = {name: p.grad.detach() for name, p in model.named_parameters() if p.grad is not None}
    return out.logits.detach().float(), grads


def _whole_tile_leak(query, key, value, cu_seqlens, window, scaling):
    """The same entry called with the row as one document and no window: what a mask off by one would read."""
    one_row = torch.tensor([0, cu_seqlens[-1]], dtype=cu_seqlens.dtype)
    return _windowed_flash_attention(query, key, value, one_row, int(cu_seqlens[-1]), scaling)


def _model_under(patches, model, ids, position_ids):
    """One tiny model's loss and gradients inside these patches, on one exit stack so a failure still unpicks."""
    with ExitStack() as stack:
        for entered in patches:
            stack.enter_context(entered)
        return _logits_and_grads(model.to(torch.bfloat16), ids, position_ids)


def test_the_model_runs_its_sliding_layers_on_the_flash_entry():
    """On a tiny Gemma 4 the model's windowed layer reaches the flash entry and its global layer keeps FlexAttention.
    The loss and every gradient then sit within bf16 residue of the same weights with the switch off, where both
    layers stay on FlexAttention, and far closer than the same entry reading a window and a document off."""
    register_flex_sliding_attention()
    torch.manual_seed(0)
    plain, candidate, leaked = (tiny_family_model(TINY_GEMMA4_TEXT_FLEX_FAMILY) for _ in range(3))
    candidate.load_state_dict(plain.state_dict())
    leaked.load_state_dict(plain.state_dict())
    for model in (plain, candidate, leaked):
        model.config.get_text_config()._attn_implementation = SDPA_FLEX_SLIDING
    text_config = candidate.config.get_text_config()
    row = [150, 30, 90]
    ids = torch.randint(3, text_config.vocab_size, (1, sum(row)), generator=torch.Generator().manual_seed(0))
    position_ids = torch.cat([torch.arange(n) for n in row])[None]
    calls = windowed_flash_calls(candidate)
    assert len(calls) == 1, "premise: the tiny model's windowed layers share one call"
    call = next(iter(calls))

    def shared(*extra):
        return [
            patch.object(flex_attention_module, "_validate_device", no_device_check),
            patch.dict(ALL_ATTENTION_FUNCTIONS._global_mapping, {SDPA_FLEX_SLIDING: flex_sliding_on_cpu}),
            patch.object(sdpa_flex_sliding, "_window_flash_kernel", lambda: _recording([])),
            *extra,
        ]

    flex_calls, flash_calls = [], []
    logits, grads = _model_under(
        shared(
            patch.object(sdpa_flex_sliding, "_compiled_flex", _uncompiled(flex_calls)),
            patch.object(sdpa_flex_sliding, "_window_flash_kernel", lambda: _recording(flash_calls)),
        ),
        candidate,
        ids,
        position_ids,
    )
    reference_calls = []
    plain_logits, plain_grads = _model_under(
        shared(
            patch.object(sdpa_flex_sliding, "_compiled_flex", _uncompiled(reference_calls)),
            patch.object(sdpa_flex_sliding, "sliding_flash_enabled", lambda: False),
        ),
        plain,
        ids,
        position_ids,
    )
    leak_logits, leak_grads = _model_under(
        shared(
            patch.object(sdpa_flex_sliding, "_compiled_flex", _uncompiled([])),
            patch.object(sdpa_flex_sliding, "_windowed_flash_attention", _whole_tile_leak),
        ),
        leaked,
        ids,
        position_ids,
    )
    assert flash_calls == [
        {
            "cu_seqlens": [0, *torch.tensor(row).cumsum(0).tolist()],
            "window_size": (call.window - 1, 0),
            "causal": True,
            "softmax_scale": call.scaling,
            "heads": (call.heads, call.kv_heads),
        }
    ]
    assert len(flex_calls) == 1, "only the model's global layer stays on FlexAttention"
    assert len(reference_calls) == 2, "premise: the switch off runs both layers on FlexAttention"
    assert set(grads) == set(plain_grads) == set(leak_grads)
    probe = fro_rel_err(logits, plain_logits)
    leaked_probe = fro_rel_err(leak_logits, plain_logits)
    assert probe < 5e-2, "the flash entry's loss against the all-FlexAttention run"
    assert leaked_probe > 10 * probe, "premise: a window or document off moves the loss far past bf16 residue"
    worst, worst_leaked = {}, {}
    for name, grad in plain_grads.items():
        worst[name] = fro_rel_err(grads[name].float(), grad)
        worst_leaked[name] = fro_rel_err(leak_grads[name].float(), grad)
        assert worst[name] < 10 * worst_leaked[name], name
    assert max(worst.values()) < 2e-1, max(worst, key=worst.get)


def test_the_warmup_runs_the_flash_entry_for_a_windowed_call():
    """The load-time warm-up builds the flash entry's training and forward-only graphs, so no rank builds one at its
    first long call."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_GEMMA4_TEXT_FLEX_FAMILY)
    model.config.get_text_config()._attn_implementation = SDPA_FLEX_SLIDING
    warmed = []

    def record(query, key, value, cu_seqlens, window, scaling):
        warmed.append((tuple(query.shape), cu_seqlens.tolist(), window, query.requires_grad))
        return query.transpose(1, 2) * 0

    with (
        patch.object(flex_attention_module, "_validate_device", no_device_check),
        patch.object(sdpa_flex_sliding, "_compiled_flex", _uncompiled([])),
        patch.object(sdpa_flex_sliding, "_window_flash_kernel", lambda: windowed_varlen_flash),
        patch.object(sdpa_flex_sliding, "_windowed_flash_attention", record),
    ):
        warm_flex_sliding_kernels(model, dtype=torch.bfloat16, device=torch.device("cpu"))
    call = next(iter(windowed_flash_calls(model)))
    seq = 2 * call.window + 3
    assert warmed == [
        ((1, call.heads, seq, call.head_dim), [0, call.window, seq], call.window, True),
        ((1, call.heads, seq, call.head_dim), [0, call.window, seq], call.window, False),
    ]


def _warm_with(entry, model):
    with (
        patch.object(flex_attention_module, "_validate_device", no_device_check),
        patch.object(sdpa_flex_sliding, "_compiled_flex", _uncompiled([])),
        patch.object(sdpa_flex_sliding, "_window_flash_kernel", lambda: windowed_varlen_flash),
        patch.object(sdpa_flex_sliding, "_windowed_flash_attention", entry),
    ):
        warm_flex_sliding_kernels(model, dtype=torch.bfloat16, device=torch.device("cpu"))


def test_a_warmup_launch_failure_keeps_the_sliding_layers_on_flex(monkeypatch, caplog):
    """An FA2 build with no kernel for this GPU (the Hopper image's arch-90 build on sm_100 or sm_120) imports, then
    fails its first launch: the warm-up warns once and the dispatch keeps FlexAttention instead of raising at load."""
    monkeypatch.setattr(sdpa_flex_sliding, "_window_flash_launch_failed", False)
    model = tiny_family_model(TINY_GEMMA4_TEXT_FLEX_FAMILY)
    model.config.get_text_config()._attn_implementation = SDPA_FLEX_SLIDING
    attempts = []

    def no_kernel_image(*args):
        attempts.append(1)
        raise RuntimeError("CUDA error: no kernel image is available for execution on the device")

    with caplog.at_level(logging.WARNING, logger=sdpa_flex_sliding.logger.name):
        _warm_with(no_kernel_image, model)
    warnings = [r.getMessage() for r in caplog.records if "Windowed sliding flash is off" in r.getMessage()]
    assert len(warnings) == 1 and "no kernel image" in warnings[0]
    assert attempts == [1], "one failed launch per process, whatever the number of sliding calls"
    lengths, window = WINDOWED_ROWS[0]
    (query, key, value), mask = _tensors(lengths, window, cuda_like=False)
    assert _serves(query, key, value, mask, window) is None, "the dispatch keeps the path the base takes"


def test_a_working_warmup_leaves_the_windowed_entry_on(monkeypatch):
    """sm_90 as today: the warm-up launches, the flag stays unset and the dispatch still takes the flash entry."""
    monkeypatch.setattr(sdpa_flex_sliding, "_window_flash_launch_failed", False)
    model = tiny_family_model(TINY_GEMMA4_TEXT_FLEX_FAMILY)
    model.config.get_text_config()._attn_implementation = SDPA_FLEX_SLIDING
    _warm_with(lambda query, *args: query.transpose(1, 2) * 0, model)
    assert sdpa_flex_sliding._window_flash_launch_failed is False
    lengths, window = WINDOWED_ROWS[0]
    (query, key, value), mask = _tensors(lengths, window, cuda_like=False)
    assert _serves(query, key, value, mask, window) is not None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
