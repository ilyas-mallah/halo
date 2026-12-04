"""Inkling 2's fused block attention residual patch: reaches both modeling modules (Inkling 2 and Mini's looped copy),
keeps the eager forward on CPU bit-identical to the eager fp32 chain, and gates the fused Triton kernel to CUDA and to the
shapes its tiles hold, so any unseen shape falls back to the eager chain instead of raising. The kernel's own forward and
backward against the eager chain are proven on GPU (``tests/gpu/kernels/test_inkling2_block_residual.py``) and under
Triton's interpreter on CPU (``tests/cpu/kernels/test_inkling2_block_residual.py``)."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.kernels.block_residual import _shape_supported, supports_fused_block_attention_residual
from halo.models.families import inkling2 as family
from halo.models.families.inkling2 import apply_inkling2_patches

_HIDDEN = 32
_MODULES = [(inkling2_modeling, "Inkling2"), (inkling2_loop_modeling, "Inkling2Loop")]
_IDS = ["inkling2", "inkling2_loop"]


def _pristine(module):
    """A second execution of the modeling module: patching replaces the imported class's forward process-wide, so an
    earlier test in the session may have installed ours."""
    spec = importlib.util.find_spec(module.__name__)
    pristine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pristine)
    return pristine


def _eager(module, block_states, partial):
    stacked = torch.cat([block_states, partial.unsqueeze(-2)], dim=-2).float()
    stacked = module.norm(stacked)
    hidden = stacked.shape[-1]
    queries = module.query.float().view(-1, hidden)
    weights = (stacked @ queries.T * hidden**-0.5).softmax(dim=-2)
    return (weights.transpose(-1, -2) @ stacked).unbind(-2)


@pytest.mark.parametrize(("modeling", "prefix"), _MODULES, ids=_IDS)
def test_the_patch_reaches_the_block_residual_of_each_module(modeling, prefix):
    apply_inkling2_patches()
    patched = getattr(modeling, prefix + "BlockAttentionResidual").forward
    assert patched is family._block_attention_residual_forward
    assert Path(patched.__code__.co_filename) == Path(family.__file__)


def test_supports_fused_block_attention_residual_holds_cuda_only():
    block_states = torch.zeros(1, 2, _HIDDEN)
    partial = torch.zeros(1, _HIDDEN)
    query = torch.zeros(1, _HIDDEN)
    assert not supports_fused_block_attention_residual(block_states, partial, query)
    assert not supports_fused_block_attention_residual(
        block_states.to(torch.bfloat16), partial.to(torch.bfloat16), query
    )


@pytest.mark.parametrize("num_queries", [1, 3], ids=["one_query", "three_queries"])
@pytest.mark.parametrize("blocks", [0, 1, 8])
def test_the_cpu_fallback_is_the_eager_chain_bit_for_bit(num_queries, blocks):
    config = SimpleNamespace(hidden_size=_HIDDEN, _attn_implementation="eager")
    module = inkling2_modeling.Inkling2BlockAttentionResidual(config, num_queries=num_queries)
    torch.nn.init.normal_(module.query, std=1.0)
    block_states = torch.randn(2, 5, blocks, _HIDDEN)
    partial = torch.randn(2, 5, _HIDDEN)
    for got, want in zip(
        family._block_attention_residual_forward(module, block_states, partial),
        _eager(module, block_states, partial),
        strict=True,
    ):
        assert torch.equal(got, want)
        assert got.dtype == torch.float32


@pytest.mark.parametrize(
    ("block_shape", "partial_shape", "query_shape", "supported"),
    [
        ((2, 3, 5, 64), (2, 3, 64), (3, 64), True),
        ((2, 5, 3, 33), (2, 5, 33), (1, 33), True),
        ((3, 4, 2, 32), (3, 4, 32), (2, 32), True),
        ((1, 1, 1, 32), (1, 1, 32), (4, 32), True),
        ((1, 15, 32), (1, 32), (1, 32), True),
        ((1, 16, 32), (1, 32), (1, 32), False),
        ((1, 2, 32), (1, 32), (5, 32), False),
        ((1, 2, 32), (1, 32), (1, 64), False),
        ((2, 5, 3, 32), (2, 3, 32), (1, 32), False),
        ((32,), (32,), (1, 32), False),
        ((1, 2, 32), (1, 32), (0, 32), False),
    ],
    ids=[
        "batch_above_one",
        "odd_hidden",
        "two_queries",
        "four_queries",
        "fifteen_blocks",
        "sixteen_blocks",
        "five_queries",
        "query_width_mismatch",
        "partial_leading_mismatch",
        "no_finished_block_axis",
        "zero_queries",
    ],
)
def test_the_shape_gate_decides_each_unseen_shape(block_shape, partial_shape, query_shape, supported):
    assert _shape_supported(torch.empty(block_shape), torch.empty(partial_shape), torch.empty(query_shape)) is supported


@pytest.mark.parametrize(
    ("num_queries", "hidden", "blocks"),
    [(2, _HIDDEN, 3), (4, _HIDDEN, 1), (1, 33, 3), (3, 7, 1)],
    ids=["two_queries", "four_queries", "odd_hidden", "odd_hidden_three_queries"],
)
def test_the_eager_fallback_holds_at_unseen_shapes(num_queries, hidden, blocks):
    config = SimpleNamespace(hidden_size=hidden, _attn_implementation="eager")
    module = inkling2_modeling.Inkling2BlockAttentionResidual(config, num_queries=num_queries)
    torch.nn.init.normal_(module.query, std=1.0)
    block_states = torch.randn(2, 5, blocks, hidden)
    partial = torch.randn(2, 5, hidden)
    for got, want in zip(
        family._block_attention_residual_forward(module, block_states, partial),
        _eager(module, block_states, partial),
        strict=True,
    ):
        assert torch.equal(got, want)
        assert got.dtype == torch.float32


def test_the_forward_dispatches_to_the_fused_kernel_only_when_supported(monkeypatch):
    config = SimpleNamespace(hidden_size=_HIDDEN, _attn_implementation="eager")
    module = inkling2_modeling.Inkling2BlockAttentionResidual(config, num_queries=1)
    torch.nn.init.normal_(module.query, std=1.0)
    block_states = torch.randn(2, 5, 3, _HIDDEN)
    partial = torch.randn(2, 5, _HIDDEN)

    calls = []

    def _fused(states, partial_states, query):
        calls.append((tuple(states.shape), tuple(partial_states.shape), tuple(query.shape)))
        return (states.new_zeros(states.shape[0], states.shape[1], _HIDDEN),)

    monkeypatch.setattr(family, "supports_fused_block_attention_residual", lambda states, partial_states, query: True)
    monkeypatch.setattr(family, "fused_block_attention_residual", _fused)
    out = family._block_attention_residual_forward(module, block_states, partial)
    assert calls == [(tuple(block_states.shape), tuple(partial.shape), tuple(module.query.shape))]
    assert len(out) == 1 and out[0].shape == (2, 5, _HIDDEN)

    calls.clear()
    monkeypatch.setattr(family, "supports_fused_block_attention_residual", lambda states, partial_states, query: False)
    eager = family._block_attention_residual_forward(module, block_states, partial)
    assert not calls
    assert len(eager) == 1 and eager[0].shape == (2, 5, _HIDDEN)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
