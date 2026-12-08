"""``inkling2_relative_flex`` off CUDA: its block mask against the dense mask it stands for, its logits against the
eager path on padded and packed rows, KV-cache decoding, the warm-up's coverage of the first training and scoring
rows, the family's short convolutions on packed rows, and the resolver's choice of the kernel."""

from __future__ import annotations

import contextlib
import math
from unittest import mock

import pytest
import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
from torch._inductor.exc import InductorError
from torch.nn.attention import flex_attention as flex_attention_module
from torch.nn.attention.flex_attention import create_block_mask, create_mask, flex_attention

from halo.kernels.unfused_kernels import resolve_unfused_kernels
from halo.model_loading.parallel import whole_model
from halo.models.attention import inkling2_relative_flex as kernel
from halo.models.attention import selection
from halo.models.attention.gpt_oss_sinks import SinksPolicy
from halo.models.attention.inkling2_relative_flex import (
    INKLING2_RELATIVE_FLEX,
    register_inkling2_relative_flex,
    resolve_kernel_options,
    warm_inkling2_relative_flex_kernels,
)
from halo.models.attention.selection import _TOOLKIT_ATTENTION_REGISTRARS, resolve_attn_implementation
from halo.models.families import inkling2 as family
from halo.models.families.inkling2 import UPSTREAM_GET_RELATIVE_DISTANCE, apply_inkling2_patches
from halo.models.introspection.loops import layer_passes
from halo.models.moe.family_specs import MOE_FAMILY_SPECS, find_moe_family_spec
from tests.common.composite_rows import composite_model_and_rows
from tests.common.flex_sliding import no_device_check
from tests.common.inkling2 import excite_messages
from tests.common.short_convolution_reference import dynamic_chain, static_chain
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

# Past the tiny config's 16-token window and relative extent.
LENGTH = 48
UPSTREAM_SHORT_CONVOLUTION = inkling2_modeling.Inkling2ShortConvolution.forward
UPSTREAM_DYNAMIC_CONVOLUTION = inkling2_modeling.Inkling2DynamicShortConvolution.forward
DOCUMENTS = (20, 33, 11)
TOLERANCE = 2e-4


@pytest.fixture(autouse=True)
def patched_family():
    apply_inkling2_patches()
    register_inkling2_relative_flex()


@pytest.fixture(autouse=True)
def dynamo_cache_limit():
    """Dynamo's graph limit, present and as the file found it for every test: a warm-up raises it, and a
    ``monkeypatch.setattr`` on the config module used to leave the attribute deleted for the tests after it."""
    saved = getattr(torch._dynamo.config, "cache_size_limit", 8)
    torch._dynamo.config.cache_size_limit = saved
    yield
    torch._dynamo.config.cache_size_limit = saved


@pytest.fixture
def fresh_dynamo():
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


# Inkling 2, and Inkling-2-Mini, whose looped layers call the kernel once per pass.
FAMILIES = ("inkling2_text", "inkling2_loop_text")


def _model(dtype: torch.dtype = torch.float32, family: str = "inkling2_text"):
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[family])
    excite_messages(model)
    return model.to(dtype)


def _layer_calls(model) -> int:
    return sum(layer_passes(model.config))


def _ids(model, *shape, seed: int = 1) -> torch.Tensor:
    return torch.randint(3, model.config.vocab_size, shape, generator=torch.Generator().manual_seed(seed))


def _packed_positions(documents=DOCUMENTS) -> torch.Tensor:
    return torch.cat([torch.arange(n) for n in documents]).unsqueeze(0)


@contextlib.contextmanager
def kernel_on_cpu(calls: list | None = None, options: list | None = None, *, backend: str = "aot_eager"):
    """The kernel on Dynamo's eager backend, which a CPU runs, with FlexAttention's refusal of a CPU backward lifted.
    ``calls`` receives the ``(queries, keys)`` of each compiled call and ``options`` its ``kernel_options``."""
    compiled = torch.compile(flex_attention, dynamic=True, backend=backend)

    def traced(query, key, value, **kwargs):
        if calls is not None:
            calls.append((query.shape[2], key.shape[2]))
        if options is not None:
            options.append(kwargs["kernel_options"])
        return compiled(query, key, value, **kwargs)

    with (
        mock.patch.object(flex_attention_module, "_validate_device", no_device_check),
        mock.patch.object(kernel, "_compiled_flex", traced),
    ):
        yield


def _logits(model, attn_implementation: str, input_ids, **kwargs) -> torch.Tensor:
    model.config._attn_implementation = attn_implementation
    with torch.no_grad():
        return model(input_ids=input_ids, use_cache=False, **kwargs).logits


def _gap(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a - b).abs().max() / b.abs().max()).item()


def _dense_reference(position_ids, padding_mask, window, batch, length) -> torch.Tensor:
    """``[batch, q_len, kv_len]``, written over the document index of each token as the eager mask reads it."""
    documents = (position_ids.expand(batch, -1) == 0).cumsum(dim=-1)
    index = torch.arange(length)
    keep = (index[:, None] >= index[None, :]) & (documents[:, :, None] == documents[:, None, :])
    if window is not None:
        keep = keep & (index[:, None] - index[None, :] < window)
    if padding_mask is not None:
        keep = keep & padding_mask.bool()[:, None, :]
    return keep


def _left_padded(batch: int, length: int) -> torch.Tensor:
    mask = torch.ones(batch, length, dtype=torch.long)
    mask[-1, :37] = 0
    return mask


def _right_padded(batch: int, length: int) -> torch.Tensor:
    mask = torch.ones(batch, length, dtype=torch.long)
    mask[0, -150:] = 0
    return mask


# Past FlexAttention's 128-token tile, so the block layout has full, partial and empty blocks.
_MASK_LENGTH = 520
_MASK_CASES = {
    "one document": (torch.arange(_MASK_LENGTH).unsqueeze(0), None, None, 1),
    "window": (torch.arange(_MASK_LENGTH).unsqueeze(0), None, 300, 1),
    "packed row": (_packed_positions((260, 219, 41)), None, None, 1),
    "packed row, window": (_packed_positions((260, 219, 41)), None, 300, 1),
    "left padding": (torch.arange(_MASK_LENGTH).unsqueeze(0), _left_padded(2, _MASK_LENGTH), None, 2),
    "right padding, window": (torch.arange(_MASK_LENGTH).unsqueeze(0), _right_padded(2, _MASK_LENGTH), 300, 2),
}


@pytest.mark.parametrize("case", list(_MASK_CASES))
def test_the_block_mask_is_the_dense_mask_of_the_documents_window_and_padding(case):
    position_ids, padding_mask, window, batch = _MASK_CASES[case]
    reference = _dense_reference(position_ids, padding_mask, window, batch, _MASK_LENGTH)

    def reference_mod(b, h, q_idx, kv_idx):
        return reference[b, q_idx, kv_idx]

    expected = create_block_mask(reference_mod, B=batch, H=None, Q_LEN=_MASK_LENGTH, KV_LEN=_MASK_LENGTH, device="cpu")
    block_mask = kernel._batch_block_mask(position_ids, padding_mask, window, batch, _MASK_LENGTH)
    per_score = create_mask(block_mask.mask_mod, batch, 1, _MASK_LENGTH, _MASK_LENGTH, device="cpu")
    assert torch.equal(per_score[:, 0], reference)
    assert torch.equal(block_mask.to_dense(), expected.to_dense())
    assert torch.equal(block_mask.kv_num_blocks, expected.kv_num_blocks)
    full_blocks, expected_full_blocks = block_mask.full_kv_num_blocks, expected.full_kv_num_blocks
    assert full_blocks is not None and expected_full_blocks is not None
    assert torch.equal(full_blocks, expected_full_blocks)
    assert expected_full_blocks.sum() > 0, "premise: the case has full blocks"


def test_a_row_shorter_than_two_tiles_pads_with_tokens_that_reach_themselves_alone():
    length, padded = 40, kernel._MIN_ROW_LENGTH
    block_mask = kernel._batch_block_mask(_packed_positions((25, 15)), None, 10, 1, length)
    per_score = create_mask(block_mask.mask_mod, 1, 1, padded, padded, device="cpu")[0, 0]
    reference = _dense_reference(_packed_positions((25, 15)), None, 10, 1, length)[0]
    assert torch.equal(per_score[:length, :length], reference)
    assert not per_score[:length, length:].any() and not per_score[length:, :length].any()
    assert torch.equal(per_score[length:, length:], torch.eye(padded - length, dtype=torch.bool))


def test_one_forward_caches_the_batched_block_mask():
    position_ids = _packed_positions()
    length = sum(DOCUMENTS)
    padding_mask = _left_padded(2, length)
    first = kernel._batch_block_mask(position_ids, padding_mask, 16, 2, length)
    assert kernel._batch_block_mask(position_ids, padding_mask, 16, 2, length) is first
    assert kernel._batch_block_mask(position_ids, padding_mask, None, 2, length) is not first
    assert kernel._batch_block_mask(position_ids, padding_mask.clone(), 16, 2, length) is not first


@pytest.mark.parametrize("batch", [1, 2, 3])
@pytest.mark.parametrize(("length", "window"), [(91, 13), (263, None)])
def test_batched_flex_matches_each_row_for_outputs_and_gradients(batch, length, window):
    positions = torch.cat([_packed_positions((11 + i * 19, length - 11 - i * 19)) for i in range(batch)])
    mask = torch.ones(batch, length, dtype=torch.int32)
    for i, row in enumerate(mask):
        row[: i + 2] = 0
        row[length - 3 * i :] = 0

    generator = torch.Generator().manual_seed(7)
    qkv = tuple(torch.randn(batch, heads, length, 8, generator=generator, requires_grad=True) for heads in (4, 2, 2))
    bias = torch.randn(batch, length, 4, 29, generator=generator, requires_grad=True)
    sinks = torch.randn(batch, 4, length, 1, generator=generator, requires_grad=True)
    planes = (*qkv, bias, sinks)
    grad_out = torch.randn(batch, length, 4, 8, generator=generator)

    module = torch.nn.Module()

    def attention(inputs, row_mask, position_ids):
        query, key, value, bias, sinks = inputs
        return kernel.inkling2_relative_flex_attention(
            module,
            query,
            key,
            value,
            row_mask,
            8**-0.5,
            sliding_window=window,
            position_bias=bias.transpose(1, 2),
            sinks=sinks,
            position_ids=position_ids,
        )[0]

    calls: list = []
    with kernel_on_cpu(calls, backend="eager"):
        actual = attention(planes, mask, positions)
        assert len(calls) == 1
        grads = torch.autograd.grad(actual, planes, grad_out)
        expected = []
        expected_grads = []
        for i in range(batch):
            row_planes = tuple(plane[i : i + 1].detach().clone().requires_grad_() for plane in planes)
            row_out = attention(row_planes, mask[i : i + 1], positions[i : i + 1])
            expected.append(row_out)
            expected_grads.append(torch.autograd.grad(row_out, row_planes, grad_out[i : i + 1]))
    assert len(calls) == 1 + batch
    torch.testing.assert_close(actual, torch.cat(expected), rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(
        grads, tuple(torch.cat(g) for g in zip(*expected_grads, strict=True)), rtol=2e-5, atol=2e-6
    )


def test_a_padded_batch_matches_eager():
    model = _model()
    input_ids = _ids(model, 2, LENGTH)
    attention_mask = torch.ones_like(input_ids)
    attention_mask[1, :7] = 0
    eager = _logits(model, "eager", input_ids, attention_mask=attention_mask)
    calls: list = []
    with kernel_on_cpu(calls):
        flex = _logits(model, INKLING2_RELATIVE_FLEX, input_ids, attention_mask=attention_mask)
    assert len(calls) == model.config.num_hidden_layers, "one call per layer"
    real = attention_mask.bool()
    assert _gap(flex[real], eager[real]) < TOLERANCE


def test_the_epilogue_hands_the_fused_rescale_the_share_and_one_row_each(monkeypatch):
    """The fused arm is CUDA's, so the gate is forced here: the epilogue must pass the sigmoid share and one row per
    batch entry, the row longer than the share where the padding took the queries past a tile."""
    model = _model()
    input_ids = _ids(model, 2, LENGTH)
    eager = _logits(model, "eager", input_ids)
    seen: list = []

    def recorder(share, rows):
        seen.append((tuple(share.shape), [tuple(row.shape) for row in rows]))
        out = torch.cat(rows)[:, :, : share.shape[-1]]
        return (out.float() * share.unsqueeze(-1)).to(out.dtype).transpose(1, 2).contiguous()

    monkeypatch.setattr(kernel, "supports_fused_sink_rescale", lambda x: True)
    monkeypatch.setattr(kernel, "fused_sink_rescale", recorder)
    with kernel_on_cpu():
        flex = _logits(model, INKLING2_RELATIVE_FLEX, input_ids)
    assert len(seen) == model.config.num_hidden_layers, "one call per layer, both rows at once"
    (batch, heads, length), rows = seen[0]
    assert (batch, length) == (2, LENGTH) and len(rows) == 2
    assert all(row[0] == 1 and row[1] == heads and row[2] > length for row in rows), rows
    assert _gap(flex, eager) < TOLERANCE


def test_an_unfused_sink_rescale_keeps_the_eager_epilogue(monkeypatch):
    model = _model()
    input_ids = _ids(model, 2, LENGTH)
    monkeypatch.setenv("HALO_UNFUSED_KERNELS", "sink_rescale")
    resolve_unfused_kernels.cache_clear()
    monkeypatch.setattr(kernel, "supports_fused_sink_rescale", lambda x: True)
    monkeypatch.setattr(kernel, "fused_sink_rescale", lambda share, rows: pytest.fail("sink_rescale is unfused"))
    try:
        with kernel_on_cpu():
            _logits(model, INKLING2_RELATIVE_FLEX, input_ids)
    finally:
        resolve_unfused_kernels.cache_clear()


def test_an_uncached_forward_builds_no_dense_relative_distance():
    """transformers 5.24 builds two int64 ``[q_len, kv_len]`` distance matrices per forward, of which the kernel reads
    the shape alone: every layer gets a zero-stride view."""
    bias_cls = inkling2_modeling.Inkling2RelativePositionBias
    patched, seen = bias_cls.forward, []

    def recording(self, hidden_states, relative_distance, position_ids):
        seen.append(relative_distance)
        return patched(self, hidden_states, relative_distance, position_ids)

    model = _model()
    with mock.patch.object(bias_cls, "forward", recording), kernel_on_cpu():
        _logits(model, INKLING2_RELATIVE_FLEX, _ids(model, 1, LENGTH))
    assert len(seen) == model.config.num_hidden_layers
    assert all(d.shape == (LENGTH, LENGTH) and d.untyped_storage().nbytes() == d.element_size() for d in seen)


def test_the_eager_bias_rebuilds_the_distances_upstream_builds():
    model = _model()
    input_ids = _ids(model, 2, LENGTH)
    patched = _logits(model, "eager", input_ids)
    with mock.patch.object(inkling2_modeling, "get_relative_distance", UPSTREAM_GET_RELATIVE_DISTANCE):
        upstream = _logits(model, "eager", input_ids)
    torch.testing.assert_close(patched, upstream, rtol=0, atol=0)


def test_an_image_row_runs_its_vision_tower_on_the_eager_attention():
    """The composite's vision config takes the kernel's name with the text config, and its attention passes no
    relative bias or sinks."""
    torch.manual_seed(0)
    model, image_row, _ = composite_model_and_rows("inkling2")
    model.eval()
    row = {key: value for key, value in image_row.items() if key != "labels"}
    input_ids = row.pop("input_ids")
    eager = _logits(model, "eager", input_ids, **row)
    assert model.config.vision_config._attn_implementation == "eager"
    calls: list = []
    with kernel_on_cpu(calls):
        flex = _logits(model, INKLING2_RELATIVE_FLEX, input_ids, **row)
    assert model.config.vision_config._attn_implementation == INKLING2_RELATIVE_FLEX
    assert len(calls) == model.config.text_config.num_hidden_layers, "the text layers alone reach the kernel"
    assert _gap(flex, eager) < TOLERANCE


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("attn_implementation", ["eager", INKLING2_RELATIVE_FLEX])
def test_a_packed_row_scores_each_document_as_that_document_alone(attn_implementation, family):
    """On eager the attention reads the documents off its own mask, so the row isolates through the convolution
    patches alone."""
    model = _model(family=family)
    input_ids = _ids(model, 1, sum(DOCUMENTS), seed=2)
    with kernel_on_cpu():
        packed = _logits(model, attn_implementation, input_ids, position_ids=_packed_positions())
        alone = torch.cat(
            [_logits(model, attn_implementation, document) for document in input_ids.split(DOCUMENTS, dim=1)], dim=1
        )
        crossed = _logits(model, attn_implementation, input_ids)
    assert _gap(packed, alone) < TOLERANCE
    assert _gap(crossed, alone) > 100 * TOLERANCE, "premise: the row read as one document differs"


@pytest.mark.parametrize("family", FAMILIES)
def test_packed_gradients_are_the_documents_alone_on_eager(family):
    """The convolution patches carry the gradient of each document to its own tokens only."""
    model = _model(family=family)
    model.config._attn_implementation = "eager"
    input_ids = _ids(model, 1, sum(DOCUMENTS), seed=2)

    def gradients(ids, **kwargs) -> dict[str, torch.Tensor]:
        model.zero_grad(set_to_none=True)
        model(input_ids=ids, use_cache=False, **kwargs).logits.float().square().mean(-1).sum().backward()
        return {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}

    packed = gradients(input_ids, position_ids=_packed_positions())
    alone: dict[str, torch.Tensor] = {}
    for document in input_ids.split(DOCUMENTS, dim=1):
        for name, grad in gradients(document).items():
            alone[name] = alone.get(name, 0) + grad
    assert packed.keys() == alone.keys()
    for name, grad in alone.items():
        gap = ((packed[name] - grad).abs().max() / grad.abs().max().clamp(min=1e-6)).item()
        assert gap < TOLERANCE, f"{name}: {gap:.2e}"


@pytest.mark.parametrize("attn_implementation", ["eager", INKLING2_RELATIVE_FLEX])
@pytest.mark.parametrize("shared_positions", [False, True])
def test_a_batch_with_packed_rows_uses_upstream_convolutions(attn_implementation, shared_positions):
    model = _model()
    input_ids = _ids(model, 2, sum(DOCUMENTS))
    position_ids = _packed_positions()
    if not shared_positions:
        position_ids = torch.cat((position_ids, _packed_positions(tuple(reversed(DOCUMENTS)))))
    with kernel_on_cpu():
        with (
            mock.patch.object(inkling2_modeling.Inkling2ShortConvolution, "forward", UPSTREAM_SHORT_CONVOLUTION),
            mock.patch.object(
                inkling2_modeling.Inkling2DynamicShortConvolution, "forward", UPSTREAM_DYNAMIC_CONVOLUTION
            ),
        ):
            expected = _logits(model, attn_implementation, input_ids, position_ids=position_ids)
        actual = _logits(model, attn_implementation, input_ids, position_ids=position_ids)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_the_fused_short_convolutions_read_the_positions_the_mask_and_the_scale(monkeypatch):
    """The fused arm is CUDA's, so the gates are forced here and the two kernels are replaced by the eager chains they
    stand for: each convolution must hand the kernel its weight by lag, the row's document positions, the padding mask
    without its batch axis and the output scale, and the model must come out where the tap removal put it."""
    model = _model()
    input_ids = _ids(model, 1, sum(DOCUMENTS), seed=2)
    position_ids = _packed_positions()
    attention_mask = torch.ones_like(input_ids)
    attention_mask[0, 3:5] = 0
    expected = _logits(model, "eager", input_ids, position_ids=position_ids, attention_mask=attention_mask)

    seen: dict[str, list[tuple]] = {"static": [], "dynamic": []}
    kernel_size = model.config.sconv_kernel_size

    def static_recorder(states, weight, positions, padding, *, scale):
        seen["static"].append((tuple(states.shape), tuple(weight.shape), positions.clone(), padding, scale))
        return static_chain(states, weight, positions, padding, scale)

    def dynamic_recorder(states, weight, plane, positions, padding, *, scale):
        seen["dynamic"].append((tuple(states.shape), tuple(weight.shape), tuple(plane.shape), padding, scale))
        return dynamic_chain(states, weight, plane, positions, padding, scale)

    monkeypatch.setattr(family, "supports_fused_short_convolution", lambda *operands: True)
    monkeypatch.setattr(family, "fused_short_convolution", static_recorder)
    monkeypatch.setattr(family, "supports_fused_dynamic_short_convolution", lambda *operands: True)
    monkeypatch.setattr(family, "fused_dynamic_short_convolution", dynamic_recorder)
    actual = _logits(model, "eager", input_ids, position_ids=position_ids, attention_mask=attention_mask)

    assert _gap(actual, expected) < TOLERANCE
    assert len(seen["static"]) + len(seen["dynamic"]) == 4 * model.config.num_hidden_layers
    assert seen["dynamic"], "the full-attention layers read their keys and values through the dynamic variant"
    for rows, weight, positions, padding, scale in seen["static"]:
        assert rows[0] == 1 and weight == (rows[2], kernel_size), (rows, weight)
        assert torch.equal(positions, position_ids[0])
        assert padding is not None and torch.equal(padding, attention_mask[0])
        assert scale == pytest.approx(1.0 / math.sqrt(kernel_size + 1))
    for rows, weight, plane, padding, scale in seen["dynamic"]:
        assert rows[0] == 1 and weight == (rows[2], kernel_size) and plane[0] == rows[1] and plane[2] == kernel_size
        assert padding is not None and torch.equal(padding, attention_mask[0])
        assert scale == pytest.approx(1.0 / math.sqrt(2 * kernel_size + 1))


def test_an_unfused_short_convolution_keeps_the_tap_removal(monkeypatch):
    model = _model()
    input_ids = _ids(model, 1, sum(DOCUMENTS), seed=2)
    position_ids = _packed_positions()
    expected = _logits(model, "eager", input_ids, position_ids=position_ids)
    monkeypatch.setenv("HALO_UNFUSED_KERNELS", "short_convolution,dynamic_short_convolution")
    resolve_unfused_kernels.cache_clear()
    monkeypatch.setattr(family, "supports_fused_short_convolution", lambda *operands: True)
    monkeypatch.setattr(family, "fused_short_convolution", lambda *operands, **kwargs: pytest.fail("unfused"))
    monkeypatch.setattr(family, "supports_fused_dynamic_short_convolution", lambda *operands: True)
    monkeypatch.setattr(family, "fused_dynamic_short_convolution", lambda *operands, **kwargs: pytest.fail("unfused"))
    try:
        actual = _logits(model, "eager", input_ids, position_ids=position_ids)
    finally:
        resolve_unfused_kernels.cache_clear()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_a_batch_with_one_document_per_row_runs_with_per_row_positions():
    model = _model()
    input_ids = _ids(model, 2, LENGTH)
    position_ids = torch.arange(LENGTH).unsqueeze(0).expand(2, -1).contiguous()
    with kernel_on_cpu():
        with_positions = _logits(model, INKLING2_RELATIVE_FLEX, input_ids, position_ids=position_ids)
        without = _logits(model, INKLING2_RELATIVE_FLEX, input_ids)
    assert torch.equal(with_positions, without)


def test_generation_decodes_on_the_eager_attention():
    """The prefill is a full-sequence forward on the kernel; each decode step has one query over the cached keys."""
    model = _model().eval()
    input_ids = _ids(model, 2, 30)
    attention_mask = torch.ones_like(input_ids)
    attention_mask[1, :5] = 0
    new_tokens = 8

    def generate(attn_implementation: str) -> torch.Tensor:
        model.config._attn_implementation = attn_implementation
        return model.generate(
            input_ids,
            attention_mask=attention_mask,
            max_new_tokens=new_tokens,
            min_new_tokens=new_tokens,
            do_sample=False,
            pad_token_id=0,
        )

    eager = generate("eager")
    calls: list = []
    with kernel_on_cpu(calls):
        flex = generate(INKLING2_RELATIVE_FLEX)
    assert flex.shape == (2, 30 + new_tokens)
    assert torch.equal(flex, eager)
    prefill = [(kernel._MIN_ROW_LENGTH,) * 2] * model.config.num_hidden_layers
    assert calls == prefill, "the prefill alone runs compiled attention, padded past one tile"


def _train_only_output_projections(model) -> None:
    """The first layer's attention inputs then require no gradient while grad mode is on."""
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.endswith("o_proj.linear.weight"))


@pytest.mark.usefixtures("fresh_dynamo")
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("frozen", [False, True], ids=["full", "output projections only"])
def test_a_warmed_model_compiles_nothing_on_its_first_rows(frozen, family):
    """Training and scoring, on a packed ``[1, N]`` row and on a padded ``[B, L]`` batch."""
    model = _model(torch.bfloat16, family).train()
    model.config._attn_implementation = INKLING2_RELATIVE_FLEX
    if frozen:
        _train_only_output_projections(model)
    padded_ids = _ids(model, 3, 200)
    attention_mask = torch.ones_like(padded_ids)
    attention_mask[1, :9] = 0
    rows = (
        {"input_ids": _ids(model, 1, 301, seed=2), "position_ids": _packed_positions((150, 111, 40))},
        {"input_ids": padded_ids, "attention_mask": attention_mask},
        {"input_ids": _ids(model, 1, 77, seed=3)},
    )
    calls: list = []
    with kernel_on_cpu(calls):
        warm_inkling2_relative_flex_kernels(model, dtype=torch.bfloat16, device=torch.device("cpu"))
        # Sliding and full layers share the tiny config's heads and relative extent: one signature, training and
        # forward-only, for singleton and batched inputs.
        assert len(calls) == 4
        with mock.patch.object(torch._dynamo.config, "error_on_recompile", True):
            for row in rows:
                for train in (True, False):
                    calls.clear()
                    with torch.set_grad_enabled(train):
                        logits = model(**row, use_cache=False).logits
                    if train:
                        logits.float().square().mean().backward()
                    assert len(calls) == _layer_calls(model)


def _out_of_resources() -> kernel.OutOfResources:
    """What a Triton launch raises when the tiles it was asked for do not fit the device's shared memory."""
    return kernel.OutOfResources(required=232448, limit=232448 - 1024, name="shared memory")


_SWEPT_TILES = {"BLOCK_M1": 128, "BLOCK_N1": 64, "BLOCK_M2": 64, "BLOCK_N2": 128, "num_stages": 3, "num_warps": 8}


def _signature(model) -> kernel._WarmupCall:
    """The one attention signature the tiny model's layers share, read through the warm-up's own walk."""
    model.config._attn_implementation = INKLING2_RELATIVE_FLEX
    (signature,) = kernel._warmup_calls(model)
    return signature


def _planes(signature, length: int = LENGTH, dtype: torch.dtype = torch.bfloat16):
    """``(query, key)`` of the shapes a layer of this signature hands the kernel, which is all the resolution reads."""
    return (
        torch.zeros(1, signature.heads, length, signature.head_dim, dtype=dtype),
        torch.zeros(1, signature.kv_heads, length, signature.head_dim, dtype=dtype),
    )


def test_a_swept_tile_serves_the_device_and_the_signature_it_was_measured_on(monkeypatch):
    model = _model()
    signature = _signature(model)
    query, key = _planes(signature)
    monkeypatch.setattr(kernel, "_device_major", lambda device: 9)
    monkeypatch.setitem(kernel._MEASURED_KERNEL_OPTIONS, (9, signature), _SWEPT_TILES)
    assert resolve_kernel_options(query, key, signature.extent, signature.scaling) == _SWEPT_TILES
    # Another relative extent is another signature, and it keeps the pinned tiles.
    assert resolve_kernel_options(query, key, 2 * signature.extent, signature.scaling) == kernel._PINNED_KERNEL_OPTIONS


def test_a_call_on_a_device_with_no_compute_capability_keeps_the_pinned_tiles(monkeypatch):
    """A CPU measurement cannot select a CUDA sweep's tiles, and 0 is the major it resolves to."""
    model = _model()
    signature = _signature(model)
    query, key = _planes(signature)
    monkeypatch.setitem(kernel._MEASURED_KERNEL_OPTIONS, (9, signature), _SWEPT_TILES)
    assert kernel._device_major(query.device) == 0
    assert resolve_kernel_options(query, key, signature.extent, signature.scaling) == kernel._PINNED_KERNEL_OPTIONS


def test_an_fp32_query_takes_no_tiles_even_where_one_was_measured(monkeypatch):
    model = _model()
    signature = _signature(model)
    query, key = _planes(signature, dtype=torch.float32)
    monkeypatch.setattr(kernel, "_device_major", lambda device: 9)
    monkeypatch.setitem(kernel._MEASURED_KERNEL_OPTIONS, (9, signature), _SWEPT_TILES)
    assert resolve_kernel_options(query, key, signature.extent, signature.scaling) is None


def test_a_refused_tile_leaves_its_own_signature_on_the_pinned_one(monkeypatch):
    model = _model()
    signature = _signature(model)
    other = signature._replace(extent=2 * signature.extent)
    query, key = _planes(signature)
    monkeypatch.setattr(kernel, "_device_major", lambda device: 9)
    monkeypatch.setitem(kernel._MEASURED_KERNEL_OPTIONS, (9, signature), _SWEPT_TILES)
    monkeypatch.setitem(kernel._MEASURED_KERNEL_OPTIONS, (9, other), _SWEPT_TILES)
    monkeypatch.setattr(kernel, "_refused_kernel_options", {(9, signature)})
    assert resolve_kernel_options(query, key, signature.extent, signature.scaling) == kernel._PINNED_KERNEL_OPTIONS
    assert resolve_kernel_options(query, key, other.extent, signature.scaling) == _SWEPT_TILES


def _inductor_error(reason: str) -> InductorError:
    """What the backward's autotune compile raises, its cause named in the message."""
    return InductorError(RuntimeError(reason), None)


_INDUCTOR_SHARED_MEMORY_REFUSAL = "No valid triton configs. OutOfMemoryError: out of resource: shared memory, Required: 329728, Hardware limit: 232448"


@pytest.mark.parametrize("refusal", [_out_of_resources, lambda: _inductor_error(_INDUCTOR_SHARED_MEMORY_REFUSAL)])
def test_the_warm_up_keeps_the_pinned_tiles_when_the_device_refuses_the_measured_ones(monkeypatch, caplog, refusal):
    model = _model()
    signature = _signature(model)
    query, key = _planes(signature)
    monkeypatch.setattr(kernel, "_device_major", lambda device: 9)
    monkeypatch.setitem(kernel._MEASURED_KERNEL_OPTIONS, (9, signature), _SWEPT_TILES)
    monkeypatch.setattr(kernel, "_refused_kernel_options", set())
    compiled: list = []

    def refuse_the_first_compile(call, device, dtype, position_ids):
        compiled.append(resolve_kernel_options(query, key, signature.extent, signature.scaling))
        if len(compiled) == 1:
            raise refusal()

    monkeypatch.setattr(kernel, "_compile_signature", refuse_the_first_compile)
    with caplog.at_level("WARNING", logger=kernel.logger.name):
        warm_inkling2_relative_flex_kernels(model, dtype=torch.bfloat16, device=torch.device("cpu"))
    assert compiled == [_SWEPT_TILES, kernel._PINNED_KERNEL_OPTIONS, kernel._PINNED_KERNEL_OPTIONS]
    assert {(9, signature)} == kernel._refused_kernel_options
    assert "keeps the pinned tiles" in caplog.text


def _raise_out_of_resources(*args):
    raise _out_of_resources()


@pytest.mark.parametrize("refusal", [_out_of_resources, lambda: _inductor_error(_INDUCTOR_SHARED_MEMORY_REFUSAL)])
def test_the_warm_up_takes_the_compact_tiles_when_the_device_refuses_the_pinned_ones(monkeypatch, caplog, refusal):
    """A compute capability with no sweep entry (an sm120 block holds 99 KiB): the pinned tiles refused, the compact ones
    serve every later call of the signature, and the signatures the sweeps measured keep their tiles."""
    model = _model()
    signature = _signature(model)
    query, key = _planes(signature)
    monkeypatch.setattr(kernel, "_device_major", lambda device: 12)
    monkeypatch.setattr(kernel, "_refused_kernel_options", set())
    compiled: list = []

    def refuse_the_first_compile(call, device, dtype, position_ids):
        compiled.append(resolve_kernel_options(query, key, signature.extent, signature.scaling))
        if len(compiled) == 1:
            raise refusal()

    monkeypatch.setattr(kernel, "_compile_signature", refuse_the_first_compile)
    with caplog.at_level("WARNING", logger=kernel.logger.name):
        warm_inkling2_relative_flex_kernels(model, dtype=torch.bfloat16, device=torch.device("cpu"))
    assert compiled[0] == kernel._PINNED_KERNEL_OPTIONS
    assert compiled[1:] and all(tiles == kernel._COMPACT_KERNEL_OPTIONS for tiles in compiled[1:])
    assert {(12, signature)} == kernel._refused_kernel_options
    assert "keeps the compact tiles" in caplog.text
    # A second refusal, of the compact tiles, ends the warm-up as it did before.
    monkeypatch.setattr(kernel, "_compile_signature", _raise_out_of_resources)
    with pytest.raises(kernel.OutOfResources):
        warm_inkling2_relative_flex_kernels(model, dtype=torch.bfloat16, device=torch.device("cpu"))


def test_the_measured_signatures_resolve_to_their_sweep_until_a_refusal(monkeypatch):
    """The (9, 0) and (10, 3) calls: no refusal at import, and each entry's tiles reach the call unchanged."""
    assert not kernel._refused_kernel_options
    for (major, signature), tiles in kernel._MEASURED_KERNEL_OPTIONS.items():
        assert kernel._options_of(major, signature, False, torch.bfloat16, 1) == tiles
        monkeypatch.setattr(kernel, "_refused_kernel_options", {(major, signature)})
        assert kernel._options_of(major, signature, False, torch.bfloat16, 1) == kernel._PINNED_KERNEL_OPTIONS
        # A device with no entry (sm103) keeps the pinned tiles until it refuses them.
        assert kernel._options_of(10, signature, False, torch.bfloat16, 1) == kernel._PINNED_KERNEL_OPTIONS


def test_a_refusal_with_no_measured_tile_to_demote_reaches_the_join(monkeypatch):
    model = _model()
    _signature(model)
    monkeypatch.setattr(kernel, "_device_major", lambda device: 9)
    monkeypatch.setattr(kernel, "_refused_kernel_options", set())
    monkeypatch.setattr(kernel, "_compile_signature", _raise_out_of_resources)
    with pytest.raises(kernel.OutOfResources):
        warm_inkling2_relative_flex_kernels(model, dtype=torch.bfloat16, device=torch.device("cpu"))


def test_an_inductor_failure_that_is_not_a_shared_memory_refusal_reaches_the_join(monkeypatch):
    model = _model()
    signature = _signature(model)
    monkeypatch.setattr(kernel, "_device_major", lambda device: 9)
    monkeypatch.setitem(kernel._MEASURED_KERNEL_OPTIONS, (9, signature), _SWEPT_TILES)
    monkeypatch.setattr(kernel, "_refused_kernel_options", set())

    def fail_the_compile(*args):
        raise _inductor_error("CppCompileError: C++ compile error")

    monkeypatch.setattr(kernel, "_compile_signature", fail_the_compile)
    with pytest.raises(InductorError):
        warm_inkling2_relative_flex_kernels(model, dtype=torch.bfloat16, device=torch.device("cpu"))
    assert not kernel._refused_kernel_options


@pytest.mark.parametrize(("dtype", "dict_tiles"), [(torch.bfloat16, True), (torch.float32, False)])
def test_the_compiled_call_takes_the_resolved_tiles(dtype, dict_tiles):
    """The forward passes the resolution's answer, which is the pinned tiles on a 16-bit row and none on an fp32 one."""
    model = _model(dtype)
    options: list = []
    with kernel_on_cpu(options=options):
        _logits(model, INKLING2_RELATIVE_FLEX, _ids(model, 1, LENGTH))
    assert len(options) == model.config.num_hidden_layers
    if dict_tiles:
        assert all(option == kernel._PINNED_KERNEL_OPTIONS for option in options)
    else:
        assert all(option is None for option in options)


def test_the_warmup_skips_a_model_on_another_attention():
    model = _model()
    model.config._attn_implementation = "eager"
    with mock.patch.object(kernel, "inkling2_relative_flex_attention", side_effect=AssertionError("warmed")):
        warm_inkling2_relative_flex_kernels(model, dtype=torch.float32, device=torch.device("cpu"))
        model.config._attn_implementation = INKLING2_RELATIVE_FLEX
        with pytest.raises(AssertionError, match="warmed"):
            warm_inkling2_relative_flex_kernels(model, dtype=torch.float32, device=torch.device("cpu"))


def test_every_load_warms_the_kernel_behind_the_fence(monkeypatch):
    warmed = []
    monkeypatch.setattr(whole_model, "get_global_world_size", lambda: 2)
    monkeypatch.setattr(whole_model, "barrier_on_exit", lambda _: contextlib.nullcontext())
    for other in (
        "warm_fa4_kernels",
        "warm_flex_sliding_kernels",
        "warm_masked_matmul_kernels",
        "_warm_frozen_bank_kernels",
    ):
        monkeypatch.setattr(whole_model, other, lambda *args, **kwargs: None)
    monkeypatch.setattr(
        whole_model, "warm_inkling2_relative_flex_kernels", lambda model, *, dtype: warmed.append((model, dtype))
    )
    whole_model.warm_attention_kernels("model", dtype=torch.bfloat16)
    assert warmed == [("model", torch.bfloat16)]


def test_every_spec_kernel_has_its_registrar():
    named = {spec.toolkit_attention for spec in MOE_FAMILY_SPECS if spec.toolkit_attention}
    assert named == set(_TOOLKIT_ATTENTION_REGISTRARS)
    assert find_moe_family_spec("inkling2_text").toolkit_attention == INKLING2_RELATIVE_FLEX
    for name, register in _TOOLKIT_ATTENTION_REGISTRARS.items():
        assert register() == name


def _resolve(monkeypatch, pinned: str | None, *, cuda: bool) -> str:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(selection, "_detect_attention_impl", lambda: "flash_attention_2")
    config = _model().config
    return resolve_attn_implementation(config, pinned, torch.bfloat16, sinks_policy=SinksPolicy.LIVE)


@pytest.mark.parametrize(
    ("pinned", "cuda", "expected"),
    [
        (None, True, INKLING2_RELATIVE_FLEX),
        (INKLING2_RELATIVE_FLEX, True, INKLING2_RELATIVE_FLEX),
        ("sdpa", True, INKLING2_RELATIVE_FLEX),
        ("eager", True, "eager"),
        (None, False, "eager"),
        ("sdpa", False, "eager"),
        (INKLING2_RELATIVE_FLEX, False, "eager"),
    ],
)
def test_the_family_resolves_to_its_kernel_on_cuda_unless_eager_is_pinned(monkeypatch, pinned, cuda, expected):
    assert _resolve(monkeypatch, pinned, cuda=cuda) == expected


def test_a_pin_the_kernel_replaces_is_named_in_a_warning(monkeypatch, caplog):
    with caplog.at_level("WARNING", logger=selection.logger.name):
        _resolve(monkeypatch, "sdpa", cuda=True)
        assert "ignoring attn_implementation='sdpa'" in caplog.text
        caplog.clear()
        _resolve(monkeypatch, None, cuda=True)
        _resolve(monkeypatch, "eager", cuda=True)
        assert "ignoring attn_implementation" not in caplog.text


_FORWARD_TILE = {"BLOCK_M": 64, "BLOCK_N": 128}
# The tiny model's rows: the tile starts here, so rows of 301 tokens take it and rows of 77 and 9 do not. The warm-up's
# short row is 259 tokens and its long one 283.
_MIN_TOKENS = 280


@pytest.fixture
def forward_tiles(monkeypatch):
    """The tiny signature measured on a device of major 9 for full and windowed calls, a tile minimum of `_MIN_TOKENS`,
    fresh refusals and warnings and the switch unset."""
    signature = _signature(_model())
    monkeypatch.setattr(kernel, "_device_major", lambda device: 9)
    monkeypatch.setattr(
        kernel,
        "_MEASURED_FORWARD_TILES",
        {(9, signature, False): _FORWARD_TILE, (9, signature, True): _FORWARD_TILE},
    )
    monkeypatch.setattr(kernel, "_FORWARD_TILE_MIN_TOKENS", _MIN_TOKENS)
    monkeypatch.setattr(kernel, "_refused_forward_tiles", set())
    monkeypatch.setattr(kernel, "_refused_kernel_options", set())
    monkeypatch.setattr(kernel, "_said", set())
    monkeypatch.delenv(kernel.FORWARD_TILES_ENV, raising=False)
    return signature


def _flex_model(dtype: torch.dtype = torch.float32):
    """A tiny model on the kernel, as the warm-up finds it."""
    model = _model(dtype)
    model.config._attn_implementation = INKLING2_RELATIVE_FLEX
    return model


def _resolved(signature, windowed: bool = False, length: int = _MIN_TOKENS, batch: int = 1, dtype=torch.bfloat16):
    query, key = _planes(signature, length, dtype)
    query, key = query.expand(batch, -1, -1, -1), key.expand(batch, -1, -1, -1)
    return resolve_kernel_options(query, key, signature.extent, signature.scaling, windowed)


_STOCK = kernel._PINNED_KERNEL_OPTIONS
_TILED = {**kernel._PINNED_KERNEL_OPTIONS, **_FORWARD_TILE}


def test_the_switch_defaults_to_all_and_reads_off_full_and_all(monkeypatch):
    monkeypatch.delenv(kernel.FORWARD_TILES_ENV, raising=False)
    assert kernel.forward_tile_mode() == "all"
    for value, mode in (("off", "off"), ("full", "full"), ("all", "all"), (" ALL ", "all"), ("", "all")):
        monkeypatch.setenv(kernel.FORWARD_TILES_ENV, value)
        assert kernel.forward_tile_mode() == mode


def test_an_unknown_switch_value_keeps_the_stock_tile_and_says_so_once(monkeypatch, caplog, forward_tiles):
    monkeypatch.setenv(kernel.FORWARD_TILES_ENV, "everything")
    with caplog.at_level("WARNING", logger=kernel.logger.name):
        assert [kernel.forward_tile_mode() for _ in range(3)] == ["off"] * 3
        assert _resolved(forward_tiles) == _STOCK
    assert caplog.text.count("is not one of") == 1
    assert kernel.FORWARD_TILES_ENV in caplog.text


@pytest.mark.parametrize(
    ("mode", "full", "windowed"), [("off", False, False), ("full", True, False), ("all", True, True)]
)
def test_the_switch_picks_the_calls_that_take_the_forward_tile(monkeypatch, forward_tiles, mode, full, windowed):
    monkeypatch.setenv(kernel.FORWARD_TILES_ENV, mode)
    assert _resolved(forward_tiles) == (_TILED if full else _STOCK)
    assert _resolved(forward_tiles, windowed=True) == (_TILED if windowed else _STOCK)


def test_the_default_gives_full_and_windowed_calls_the_tile(forward_tiles):
    assert _resolved(forward_tiles) == _TILED
    assert _resolved(forward_tiles, windowed=True) == _TILED


def test_a_row_under_the_minimum_keeps_the_stock_tile(forward_tiles):
    for windowed in (False, True):
        assert _resolved(forward_tiles, windowed, length=_MIN_TOKENS - 1) == _STOCK
        assert _resolved(forward_tiles, windowed, length=_MIN_TOKENS) == _TILED
        assert _resolved(forward_tiles, windowed, length=_MIN_TOKENS - 1, batch=2) == _STOCK


def test_the_minimum_is_4096_tokens_and_the_measured_entries_cover_full_and_windowed_calls():
    signature = kernel._WarmupCall(24, 8, 128, 1024, 0.08838834764831845)
    assert kernel._FORWARD_TILE_MIN_TOKENS == 4096
    table = dict(kernel._MEASURED_FORWARD_TILES)
    assert table == {(9, signature, False): _FORWARD_TILE, (9, signature, True): _FORWARD_TILE}


def test_the_real_table_serves_an_h200_from_4096_tokens(monkeypatch):
    signature = kernel._WarmupCall(24, 8, 128, 1024, 0.08838834764831845)
    monkeypatch.setattr(kernel, "_device_major", lambda device: 9)
    monkeypatch.delenv(kernel.FORWARD_TILES_ENV, raising=False)
    swept = kernel._MEASURED_KERNEL_OPTIONS[(9, signature)]
    for windowed in (False, True):
        assert _resolved(signature, windowed, length=4096) == {**swept, **_FORWARD_TILE}
        assert _resolved(signature, windowed, length=4095) == swept
        assert _resolved(signature, windowed, length=129, batch=2) == swept


def test_no_option_set_carries_the_contiguous_flag(monkeypatch, forward_tiles):
    """It is wrong on packed documents off the tile edge and on a window (error 0.39 to 0.60 measured)."""
    for tile in (*kernel._MEASURED_FORWARD_TILES.values(), *kernel._MEASURED_KERNEL_OPTIONS.values()):
        assert "BLOCKS_ARE_CONTIGUOUS" not in tile
    assert "BLOCKS_ARE_CONTIGUOUS" not in kernel._PINNED_KERNEL_OPTIONS
    for mode in ("off", "full", "all"):
        monkeypatch.setenv(kernel.FORWARD_TILES_ENV, mode)
        for windowed in (False, True):
            assert "BLOCKS_ARE_CONTIGUOUS" not in (_resolved(forward_tiles, windowed) or {})


def test_the_forward_tile_merges_into_the_swept_backward_tiles(monkeypatch, forward_tiles):
    monkeypatch.setitem(kernel._MEASURED_KERNEL_OPTIONS, (9, forward_tiles), _SWEPT_TILES)
    assert _resolved(forward_tiles) == {**_SWEPT_TILES, **_FORWARD_TILE}
    assert _resolved(forward_tiles, windowed=True) == {**_SWEPT_TILES, **_FORWARD_TILE}
    assert _resolved(forward_tiles, length=_MIN_TOKENS - 1) == _SWEPT_TILES


@pytest.mark.parametrize("batch", [1, 2])
def test_the_forward_tile_does_not_depend_on_the_batch(forward_tiles, batch):
    assert _resolved(forward_tiles, batch=batch, length=4096) == _TILED


def test_a_fp32_query_a_cpu_and_a_refused_tile_take_no_forward_tile(monkeypatch, forward_tiles):
    assert _resolved(forward_tiles, dtype=torch.float32) is None
    monkeypatch.setattr(kernel, "_refused_forward_tiles", {(9, forward_tiles, False)})
    assert _resolved(forward_tiles) == _STOCK
    assert _resolved(forward_tiles, windowed=True) == _TILED
    monkeypatch.setattr(kernel, "_refused_forward_tiles", set())
    monkeypatch.setattr(kernel, "_device_major", lambda device: 0)
    assert _resolved(forward_tiles) == _STOCK


def test_a_signature_with_no_forward_tile_runs_the_stock_tile_and_says_so_once(caplog, forward_tiles):
    other = forward_tiles._replace(extent=2 * forward_tiles.extent)
    with caplog.at_level("WARNING", logger=kernel.logger.name):
        assert [_resolved(other) for _ in range(3)] == [_STOCK] * 3
    assert caplog.text.count("No forward tile was measured") == 1
    assert "stock forward tile" in caplog.text


def _flex_options_of_a_call(signature, *, split: bool, sliding_window: int | None, length: int, batch: int):
    """The ``kernel_options`` one call of the attention function hands the compiled FlexAttention."""
    options: list = []
    query = torch.randn(batch, signature.heads, length, signature.head_dim, dtype=torch.bfloat16)
    key = torch.randn(batch, signature.kv_heads, length, signature.head_dim, dtype=torch.bfloat16)
    bias = torch.randn(batch, length, signature.heads, signature.extent, dtype=torch.bfloat16).transpose(1, 2)
    sinks = torch.randn(batch, signature.heads, length, 1, dtype=torch.bfloat16)
    with (
        kernel_on_cpu(options=options),
        mock.patch.object(kernel, "far_split_plan", return_value=split),
        mock.patch.object(kernel, "merge_near_far", side_effect=lambda out, *rest: out.transpose(1, 2)),
    ):
        kernel.inkling2_relative_flex_attention(
            None,
            query,
            key,
            key,
            None,
            signature.scaling,
            sliding_window=sliding_window,
            position_bias=bias,
            sinks=sinks,
        )
    (option,) = options
    return option


@pytest.mark.parametrize(("length", "batch"), [(20, 1), (_MIN_TOKENS - 1, 2), (_MIN_TOKENS, 1), (300, 2)])
def test_the_option_dict_reaches_the_compiled_call_per_kind_of_call(monkeypatch, forward_tiles, length, batch):
    """A full layer, a sliding layer and the near call of a split full layer, under each value of the switch."""
    tiled = {**_STOCK, **_FORWARD_TILE} if length >= _MIN_TOKENS else _STOCK
    expected = {"off": (_STOCK,) * 3, "full": (tiled, _STOCK, _STOCK), "all": (tiled,) * 3}
    for mode, (full, sliding, near) in expected.items():
        monkeypatch.setenv(kernel.FORWARD_TILES_ENV, mode)
        call = {"length": length, "batch": batch}
        assert _flex_options_of_a_call(forward_tiles, split=False, sliding_window=None, **call) == full
        assert _flex_options_of_a_call(forward_tiles, split=False, sliding_window=16, **call) == sliding
        assert _flex_options_of_a_call(forward_tiles, split=True, sliding_window=None, **call) == near


def _record_compiles(monkeypatch, signature, lengths: list, resolved: list, fail=None):
    """Stand in for the warm-up's compile: it records each call's length and the options that call would run."""

    def compile_signature(call, device, dtype, position_ids, sliding_window=None):
        lengths.append(position_ids.shape[1])
        resolved.append(_resolved(call, windowed=sliding_window is not None, length=position_ids.shape[1]))
        if fail is not None:
            fail()

    monkeypatch.setattr(kernel, "_compile_signature", compile_signature)


@pytest.mark.parametrize("mode", ["off", "full", "all"])
def test_the_warm_up_compiles_one_pair_per_distinct_option_set(monkeypatch, forward_tiles, mode):
    """A short and a long row; where the switch is off the two share the stock options and one pair compiles."""
    monkeypatch.setenv(kernel.FORWARD_TILES_ENV, mode)
    torch._dynamo.config.cache_size_limit = 8
    lengths: list = []
    resolved: list = []
    _record_compiles(monkeypatch, forward_tiles, lengths, resolved)
    warm_inkling2_relative_flex_kernels(_flex_model(), dtype=torch.bfloat16, device=torch.device("cpu"))
    if mode == "off":
        assert lengths == [259, 259] and resolved == [_STOCK, _STOCK]
        assert torch._dynamo.config.cache_size_limit == 8
    else:
        assert lengths == [259, 259, 283, 283] and resolved == [_STOCK, _STOCK, _TILED, _TILED]
        assert torch._dynamo.config.cache_size_limit == kernel._GRAPH_LIMIT


_INDUCTOR_SHARED_MEMORY = "No valid triton configs. OutOfMemoryError: out of resource: shared memory, Required: 296960"


@pytest.mark.parametrize(
    "failure",
    [
        _out_of_resources,
        lambda: _inductor_error(_INDUCTOR_SHARED_MEMORY),
        lambda: RuntimeError("unknown kernel option BLOCK_M"),
    ],
    ids=["triton launch", "inductor shared memory at compile", "any other error"],
)
def test_a_forward_tile_the_compile_refuses_falls_back_to_the_stock_tile_loudly(
    monkeypatch, caplog, forward_tiles, failure
):
    lengths: list = []
    resolved: list = []

    def fail_while_tiled():
        if resolved[-1] != _STOCK:
            raise failure()

    _record_compiles(monkeypatch, forward_tiles, lengths, resolved, fail_while_tiled)
    with caplog.at_level("WARNING", logger=kernel.logger.name):
        warm_inkling2_relative_flex_kernels(_flex_model(), dtype=torch.bfloat16, device=torch.device("cpu"))
    # The short row compiles stock; the long row's full call tries the tile and is refused, then its windowed call (an
    # entry of its own) is refused too, and both end on the stock options already compiled.
    assert {(9, forward_tiles, False), (9, forward_tiles, True)} == kernel._refused_forward_tiles
    assert resolved == [_STOCK, _STOCK, _TILED, _TILED]
    assert lengths == [259, 259, 283, 283]
    assert caplog.text.count("keeps the stock forward tile") == 2
    assert "BLOCK_M" in caplog.text
    assert _resolved(forward_tiles, length=4096) == _STOCK


def test_a_failure_the_stock_tile_shares_is_not_blamed_on_the_forward_tile(monkeypatch, forward_tiles):
    def fail_always():
        raise RuntimeError("a defect that is not the tile's")

    _record_compiles(monkeypatch, forward_tiles, [], [], fail_always)
    with pytest.raises(RuntimeError, match="not the tile's"):
        warm_inkling2_relative_flex_kernels(_flex_model(), dtype=torch.bfloat16, device=torch.device("cpu"))
    assert not kernel._refused_forward_tiles


@pytest.mark.usefixtures("fresh_dynamo")
@pytest.mark.parametrize("mode", ["full", "all"])
def test_a_warmed_model_compiles_nothing_on_its_first_rows_with_the_forward_tile(monkeypatch, forward_tiles, mode):
    """Short and long rows run different options: both graphs are warmed, none compiles at a row."""
    monkeypatch.setenv(kernel.FORWARD_TILES_ENV, mode)
    model = _model(torch.bfloat16).train()
    model.config._attn_implementation = INKLING2_RELATIVE_FLEX
    rows = (
        ({"input_ids": _ids(model, 1, 301, seed=2), "position_ids": _packed_positions((150, 111, 40))}, True),
        ({"input_ids": _ids(model, 2, 77, seed=3)}, False),
        ({"input_ids": _ids(model, 1, 9, seed=4)}, False),
        ({"input_ids": _ids(model, 2, 290, seed=5)}, True),
    )
    calls: list = []
    options: list = []
    with kernel_on_cpu(calls, options):
        warm_inkling2_relative_flex_kernels(model, dtype=torch.bfloat16, device=torch.device("cpu"))
        assert len(calls) == 8
        with mock.patch.object(torch._dynamo.config, "error_on_recompile", True):
            for row, long in rows:
                for train in (True, False):
                    calls.clear()
                    options.clear()
                    with torch.set_grad_enabled(train):
                        logits = model(**row, use_cache=False).logits
                    if train:
                        logits.float().square().mean().backward()
                    assert len(calls) == _layer_calls(model)
                    assert (_TILED in options) == long
                    assert (_STOCK in options) == (not long or mode == "full")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
