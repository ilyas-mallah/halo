"""The routing of Inkling 2's one query block residual and Mini's message read to the one-program-per-token kernel
(``halo/kernels/block_residual_read.py``): off unless ``HALO_INKLING2_ONE_QUERY_READ`` is on, then taken only where the
kernel takes the tensors, and falling back to the eager chain with a warning, once per reason, where it cannot. The
kernel's own numbers are proven under Triton's interpreter (``tests/cpu/kernels/test_inkling2_block_residual_read.py``)
and on GPU (``tests/gpu/kernels/test_inkling2_block_residual_read.py``)."""

import ast
from types import SimpleNamespace

import pytest
import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig
from triton.compiler.errors import CompilationError
from triton.runtime.errors import OutOfResources, PTXASError

from halo.kernels import block_residual_read
from halo.models.families import inkling2 as family
from halo.models.families.inkling2 import apply_inkling2_patches

_HIDDEN = 32


@pytest.fixture(autouse=True)
def _no_failed_reads():
    family._failed_reads.clear()
    yield
    family._failed_reads.clear()


@pytest.fixture
def kernel(monkeypatch):
    """The switch on and the kernel faked to a zero read of the right shape, its calls recorded."""
    calls = []

    def _read(states, partial, query):
        calls.append(tuple(query.shape))
        return states.new_zeros(*states.shape[:-2], query.reshape(-1, _HIDDEN).shape[0], _HIDDEN, dtype=torch.float32)

    monkeypatch.setattr(family, "one_query_read_enabled", lambda: True)
    monkeypatch.setattr(family, "supports_fused_block_residual_read", lambda *args: True)
    monkeypatch.setattr(family, "fused_block_residual_read", _read)
    return calls


def _module(num_queries=1):
    config = Inkling2TextConfig(hidden_size=_HIDDEN)
    module = inkling2_modeling.Inkling2BlockAttentionResidual(config, num_queries=num_queries)
    torch.nn.init.normal_(module.query, std=1.0)
    return module


def _states():
    return torch.randn(2, 5, 3, _HIDDEN), torch.randn(2, 5, _HIDDEN)


def test_the_switch_is_off_unless_the_environment_names_it(monkeypatch):
    monkeypatch.delenv("HALO_INKLING2_ONE_QUERY_READ", raising=False)
    block_residual_read.one_query_read_enabled.cache_clear()
    assert block_residual_read.one_query_read_enabled() is False
    monkeypatch.setenv("HALO_INKLING2_ONE_QUERY_READ", "1")
    block_residual_read.one_query_read_enabled.cache_clear()
    assert block_residual_read.one_query_read_enabled() is True
    block_residual_read.one_query_read_enabled.cache_clear()


def test_a_one_query_read_stays_eager_with_the_switch_off(monkeypatch):
    monkeypatch.setattr(family, "one_query_read_enabled", lambda: False)
    monkeypatch.setattr(family, "supports_fused_block_residual_read", lambda *args: True)
    taken = []
    monkeypatch.setattr(family, "fused_block_residual_read", lambda *args: taken.append(args))
    module = _module()
    states, partial = _states()
    out = family._block_attention_residual_forward(module, states, partial)
    assert taken == [] and len(out) == 1 and out[0].shape == (2, 5, _HIDDEN)


def test_a_one_query_read_takes_the_kernel_with_its_query_as_one_row(kernel):
    states, partial = _states()
    out = family._block_attention_residual_forward(_module(), states, partial)
    assert kernel == [(_HIDDEN,)]
    assert len(out) == 1 and out[0].shape == (2, 5, _HIDDEN)


def test_a_three_query_read_keeps_the_three_query_kernel(kernel, monkeypatch):
    fused = []
    monkeypatch.setattr(family, "supports_fused_block_attention_residual", lambda *args: True)
    monkeypatch.setattr(
        family, "fused_block_attention_residual", lambda states, partial, query: fused.append(query.shape[0]) or ()
    )
    states, partial = _states()
    family._block_attention_residual_forward(_module(3), states, partial)
    assert kernel == [] and fused == [3]


def test_the_message_read_takes_the_kernel_with_four_queries(kernel):
    message = SimpleNamespace(query=torch.nn.Parameter(torch.randn(2, 4, _HIDDEN)))
    states, partial = _states()
    out = family._message_attention_residual_forward(message, states, partial, 1)
    assert kernel == [(4, _HIDDEN)]
    assert out.shape == (2, 5, 4, _HIDDEN)


def test_the_message_read_is_the_eager_chain_with_the_switch_off(monkeypatch):
    monkeypatch.setattr(family, "one_query_read_enabled", lambda: False)
    message = SimpleNamespace(
        query=torch.nn.Parameter(torch.randn(2, 4, _HIDDEN)),
        norm=inkling2_loop_modeling.Inkling2LoopUnweightedRMSNorm(),
    )
    states, partial = _states()
    got = family._message_attention_residual_forward(message, states, partial, 1)
    stacked = torch.cat([states, partial.unsqueeze(-2)], dim=-2).float()
    stacked = message.norm(stacked)
    weights = (stacked @ message.query[1].float().T * _HIDDEN**-0.5).softmax(dim=-2)
    assert torch.equal(got, weights.transpose(-1, -2) @ stacked)


def test_a_refused_cuda_read_warns_once_and_a_cpu_read_stays_quiet(monkeypatch, caplog):
    monkeypatch.setattr(family, "one_query_read_enabled", lambda: True)
    monkeypatch.setattr(family, "supports_fused_block_residual_read", lambda *args: False)
    monkeypatch.setattr(family, "read_shape_message", lambda *args: "an unseen refusal")
    family._warn_eager_residual_read.cache_clear()
    cuda_states = SimpleNamespace(is_cuda=True)
    with caplog.at_level("WARNING", logger=family.__name__):
        for _ in range(2):
            assert family._fused_few_query_read("block_residual", cuda_states, None, None) is None
    assert [record.getMessage().endswith("an unseen refusal.") for record in caplog.records] == [True]
    caplog.clear()
    with caplog.at_level("WARNING", logger=family.__name__):
        assert family._fused_few_query_read("block_residual", SimpleNamespace(is_cuda=False), None, None) is None
    assert not caplog.records


@pytest.mark.parametrize(
    "failure",
    [
        OutOfResources(2, 1, "shared memory"),
        PTXASError("spilled"),
        CompilationError(None, ast.Pass(), "unsupported"),
    ],
    ids=["out_of_resources", "ptxas", "compilation"],
)
def test_a_kernel_that_fails_to_build_warns_once_and_is_not_retried(monkeypatch, caplog, failure):
    monkeypatch.setattr(family, "one_query_read_enabled", lambda: True)
    monkeypatch.setattr(family, "supports_fused_block_residual_read", lambda *args: True)
    launches = []

    def _fail(*args):
        launches.append(args)
        raise failure

    monkeypatch.setattr(family, "fused_block_residual_read", _fail)
    family._warn_eager_residual_read.cache_clear()
    with caplog.at_level("WARNING", logger=family.__name__):
        for _ in range(2):
            assert family._fused_few_query_read("block_residual", torch.zeros(1, 1, 1), None, None) is None
    assert len(launches) == 1
    assert [("failed to build or launch" in record.getMessage()) for record in caplog.records] == [True]


def test_a_warm_up_that_cannot_build_leaves_the_read_eager_with_a_warning(monkeypatch, caplog):
    def _fail(*args):
        raise OutOfResources(2, 1, "shared memory")

    monkeypatch.setattr(family, "warm_fused_block_residual_read_kernels", _fail)
    family._warn_eager_residual_read.cache_clear()
    with caplog.at_level("WARNING", logger=family.__name__):
        family._warm_few_query_reads(torch.device("cpu"), torch.bfloat16, _HIDDEN, 4)
    assert family._failed_reads == {"message_residual"}
    assert any("failed to build or launch" in record.getMessage() for record in caplog.records)


def test_a_named_off_switch_keeps_each_read_eager(kernel, monkeypatch):
    monkeypatch.setattr(family, "is_kernel_fused", lambda name: name != "block_residual")
    states, partial = _states()
    family._block_attention_residual_forward(_module(), states, partial)
    assert kernel == []
    message = SimpleNamespace(
        query=torch.nn.Parameter(torch.randn(2, 4, _HIDDEN)),
        norm=inkling2_loop_modeling.Inkling2LoopUnweightedRMSNorm(),
    )
    family._message_attention_residual_forward(message, states, partial, 0)
    assert kernel == [(4, _HIDDEN)]


def test_the_warmup_layouts_follow_the_switch(monkeypatch):
    config = Inkling2TextConfig(hidden_size=_HIDDEN)
    model = SimpleNamespace(
        dtype=torch.bfloat16,
        modules=lambda: [
            inkling2_modeling.Inkling2BlockAttentionResidual(config, num_queries=1),
            inkling2_modeling.Inkling2BlockAttentionResidual(config, num_queries=3),
            inkling2_loop_modeling.Inkling2LoopBlockAttentionResidual(config),
        ],
    )
    monkeypatch.setattr(family, "one_query_read_enabled", lambda: False)
    assert family._block_residual_read_layouts(model) == set()
    monkeypatch.setattr(family, "one_query_read_enabled", lambda: True)
    assert family._block_residual_read_layouts(model) == {(torch.device("cpu"), torch.bfloat16, _HIDDEN, 1)}


def test_the_patch_still_reaches_both_residual_modules():
    apply_inkling2_patches()
    assert inkling2_modeling.Inkling2BlockAttentionResidual.forward is family._block_attention_residual_forward
    assert (
        inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual.forward
        is family._message_attention_residual_forward
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
