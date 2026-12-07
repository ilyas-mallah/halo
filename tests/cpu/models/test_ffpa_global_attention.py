#!/usr/bin/env python
"""FFPA takes Gemma 4's 512-wide causal global layers on Hopper: the packed arguments it receives, the layer's scale,
the autocast dtype, and every guard that keeps a call on the path it takes today."""

import logging
import sys
from types import SimpleNamespace

import pytest
import torch

from halo.models.attention import sdpa_flex_sliding as attention
from halo.models.attention.layout import AttentionCall
from halo.models.attention.sdpa_flex_sliding import SDPA_FLEX_SLIDING, warm_flex_sliding_kernels
from tests.common.attention_stubs import causal_attention, install_ffpa_stub
from tests.common.fake_cuda import CudaLike
from tests.common.numerics import fro_rel_err
from tests.common.sliding_reference import fp64_documents_reference

HEAD_DIM = 512
# The floor the module ships, which the fixture lowers so the stub kernel sees the few-token rows these tests build.
SHIPPED_MIN_ROW = attention._FFPA_MIN_ROW

# Two rows of two documents each, one of them uneven: the packing whose documents the parity check rebuilds.
PACKED_ROWS = [[0, 0, 0, 0, 1, 1, 1, 1], [0, 0, 1, 1, 1, 1, 1, 1]]


@pytest.fixture
def ffpa(monkeypatch):
    """Hopper, and ``ffpa_attn`` importable, over the tensors here standing in for CUDA ones."""
    monkeypatch.delenv("HALO_FFPA_TARGET", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (9, 0))
    monkeypatch.setattr(attention, "_FFPA_MIN_ROW", 1)
    monkeypatch.setattr(attention, "_ffpa_failed_targets", set())
    monkeypatch.setattr(attention, "_ffpa_launch_failed", False)
    return install_ffpa_stub(monkeypatch)


def _inputs(width: int = HEAD_DIM, dtype: torch.dtype = torch.bfloat16, seq: int = 4):
    return tuple(
        torch.randn(2, seq, heads, width, dtype=dtype).transpose(1, 2).as_subclass(CudaLike).requires_grad_()
        for heads in (4, 2, 2)
    )


def _documents(rows: list[list[int]]) -> torch.Tensor:
    """The mask transformers builds for a packed row: each query attends its own document, causally."""
    documents = torch.tensor(rows)
    return (documents[:, :, None] == documents[:, None, :]).tril().unsqueeze(1)


def _boundaries(rows: list[list[int]]) -> list[int]:
    """The document starts a packing's ids state, read off the token axis the mask packs."""
    ids = [document for row in rows for document in row]
    return [0, *[index + 1 for index in range(len(ids) - 1) if ids[index] != ids[index + 1]], len(ids)]


def _assert_matches_the_documents() -> None:
    """The call's output and all three of its gradients against an independent fp64 build of the same documents."""
    module = causal_attention(4, 2, HEAD_DIM, scaling=HEAD_DIM**-0.5)
    query, key, value = _inputs(seq=len(PACKED_ROWS[0]))
    out, _ = attention.flex_sliding_attention(module, query, key, value, _documents(PACKED_ROWS))
    batch, heads, seq, dim = query.shape
    # The layer answers in the attention interface's layout, the tokens before the heads, as the SDPA branch does.
    assert out.shape == (batch, seq, heads, dim)
    grad = torch.randn(out.shape, dtype=torch.bfloat16)
    out.backward(grad)
    expected, gradients = fp64_documents_reference(
        query, key, value, grad.transpose(1, 2), _boundaries(PACKED_ROWS), scaling=module.scaling
    )

    assert fro_rel_err(out.transpose(1, 2), expected) < 2e-2, "the output is not the attention of these documents"
    for name, got, want in zip(("query", "key", "value"), (query.grad, key.grad, value.grad), gradients, strict=True):
        assert got is not None, f"the {name} gradient never left the kernel"
        assert fro_rel_err(got, want) < 5e-2, f"the {name} gradient is not the one these documents carry"


def test_the_kernel_call_is_the_attention_of_its_documents(ffpa):
    _assert_matches_the_documents()


def _keys_and_values_swapped(query, args):
    """K and V the wrong way round: the shapes agree, so only the numbers say so."""
    return query, (args[1], args[0], *args[2:])


def _keys_and_values_cut_from_the_gradient(query, args):
    """K and V handed over detached: the forward's numbers stand, the backward's do not."""
    return query, (args[0].detach(), args[1].detach(), *args[2:])


def _kv_head_order_reversed(query, args):
    """K and V's heads reversed, every query group then reading another group's keys and values."""
    return query, (args[0].flip(1), args[1].flip(1), *args[2:])


def _mount_mutant(monkeypatch, calls, mutate) -> None:
    """The kernel FFPA loads, with one of its arguments broken on the way in."""

    def kernel(query, *args, **kwargs):
        broken_query, broken_args = mutate(query, args)
        return calls(broken_query, *broken_args, **kwargs)

    monkeypatch.setattr(attention, "load_ffpa_varlen_kernel", lambda: kernel)


@pytest.mark.parametrize(
    "mutate",
    [_keys_and_values_swapped, _keys_and_values_cut_from_the_gradient, _kv_head_order_reversed],
    ids=["keys_and_values_swapped", "keys_and_values_detached", "kv_head_order_reversed"],
)
def test_a_broken_kernel_call_fails_the_documents_check(ffpa, monkeypatch, mutate):
    _mount_mutant(monkeypatch, ffpa, mutate)
    with pytest.raises(AssertionError):
        _assert_matches_the_documents()


@pytest.mark.parametrize(
    "rows, cu_seqlens, max_len",
    [
        (None, [0, 4, 8], 4),
        ([[0, 0, 1, 1], [0, 1, 1, 1]], [0, 2, 4, 5, 8], 3),
    ],
)
def test_the_kernel_receives_the_packed_documents_and_the_native_kv_heads(ffpa, rows, cu_seqlens, max_len):
    module = causal_attention(4, 2, HEAD_DIM)
    query, key, value = _inputs()
    mask = None if rows is None else _documents(rows)
    out, weights = attention.flex_sliding_attention(module, query, key, value, mask, scaling=1.0)

    assert len(ffpa.calls) == 1
    q, k, v, cu_q, cu_k, max_q, max_k = (ffpa.calls[0][0],) + ffpa.calls[0][1]
    # THD: the tokens of every batch row in one axis, the K/V heads as the layer holds them.
    assert (q.shape, k.shape, v.shape) == ((8, 4, HEAD_DIM), (8, 2, HEAD_DIM), (8, 2, HEAD_DIM))
    assert all(t.is_contiguous() for t in (q, k, v))
    assert cu_q.dtype == torch.int32 and cu_q is cu_k
    torch.testing.assert_close(cu_q, torch.tensor(cu_seqlens, dtype=torch.int32))
    assert max_q == max_k == max_len
    assert ffpa.calls[0][2] == {"causal": True, "softmax_scale": 1.0, "enable_gqa": True}
    assert weights is None
    assert out.shape == query.shape
    out.sum().backward()
    # The stub computes the documents, so the query's gradient is not ones; what the layer's inputs keep is the point.
    assert all(t.grad is not None for t in (query, key, value)), "the kernel's output has to reach every input"


def test_the_layer_scale_is_the_default_when_the_call_passes_none(ffpa):
    module = causal_attention(4, 2, HEAD_DIM)
    query, key, value = _inputs()
    attention.flex_sliding_attention(module, query, key, value, None)
    assert ffpa.calls[0][2]["softmax_scale"] == pytest.approx(HEAD_DIM**-0.5)


def test_autocast_inputs_take_the_autocast_dtype(ffpa):
    module = causal_attention(4, 2, HEAD_DIM)
    query, key, value = _inputs(dtype=torch.float32)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out, _ = attention.flex_sliding_attention(module, query, key, value, None)
    assert all(t.dtype == torch.bfloat16 for t in (ffpa.calls[0][0],) + ffpa.calls[0][1][:2])
    assert out.dtype == torch.bfloat16


@pytest.mark.parametrize(
    "guard",
    [
        "disabled",
        "cpu",
        "blackwell",
        "width",
        "value_width",
        "dtype",
        "missing",
        "missing_function",
        "unloadable",
        "padded_row",
        "mask_of_other_queries",
        "window",
        "noncausal",
        "cross_attention",
        "uneven_heads",
        "dropout",
        "compile",
        "deterministic",
        "sinks",
        "short_row",
    ],
)
def test_a_guarded_call_keeps_the_path_it_takes_today(monkeypatch, ffpa, guard):
    monkeypatch.setenv("HALO_CHUNKED_GLOBAL_BWD", "0")
    stock = object()
    monkeypatch.setattr(attention, "_matmul_global_attention", lambda *args: stock)
    monkeypatch.setattr(
        attention.ALL_ATTENTION_FUNCTIONS, "_local_mapping", {"sdpa": lambda *args, **kwargs: (stock, None)}
    )
    width = 256 if guard == "width" else HEAD_DIM
    module = causal_attention(4, 2, width)
    query, key, value = _inputs(width, torch.float32 if guard == "dtype" else torch.bfloat16)
    mask = None
    if guard == "disabled":
        monkeypatch.setenv("HALO_FFPA_ATTENTION", "0")
    if guard == "cpu":
        query, key, value = (t.as_subclass(torch.Tensor) for t in (query, key, value))
    if guard == "blackwell":
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 0))
    if guard == "value_width":
        value = value[..., :-8]
    if guard == "missing":
        monkeypatch.setitem(sys.modules, "ffpa_attn", None)
    if guard == "missing_function":  # installed, but without the THD entry point
        sys.modules["ffpa_attn"].__dict__.clear()
    if guard == "unloadable":  # what a failed import of its compiled extension raises

        def unloadable(name):
            raise OSError("libffpa_attn.so: cannot open shared object file")

        monkeypatch.setattr(attention, "import_module", unloadable)
    if guard == "padded_row":
        # A right-padded query, whose last row's document ends before it: no document boundaries.
        mask = torch.ones(2, 1, 4, 4, dtype=torch.bool).tril()
        mask[1, 0, 3, 3] = False
    if guard == "mask_of_other_queries":
        mask = torch.ones(2, 1, 4, 4, dtype=torch.bool)
    if guard == "cross_attention":
        key, value = key[:, :, :-1], value[:, :, :-1]
    if guard == "uneven_heads":
        module = causal_attention(5, 2, width)
        query = torch.randn(2, 5, 4, width, dtype=torch.bfloat16).as_subclass(CudaLike).requires_grad_()
    if guard == "compile":
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    if guard == "deterministic":
        monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
    if guard == "short_row":
        monkeypatch.setattr(attention, "_FFPA_MIN_ROW", SHIPPED_MIN_ROW)
    kwargs = {
        "window": {"sliding_window": 2},
        "noncausal": {"is_causal": False},
        "dropout": {"dropout": 0.1},
        "sinks": {"s_aux": torch.zeros(4)},
    }.get(guard, {})
    assert attention.flex_sliding_attention(module, query, key, value, mask, **kwargs) == (stock, None)
    assert ffpa.calls == []


def test_a_row_at_the_floor_takes_the_kernel(monkeypatch, ffpa):
    monkeypatch.setattr(attention, "_FFPA_MIN_ROW", SHIPPED_MIN_ROW)
    module = causal_attention(4, 2, HEAD_DIM)
    query, key, value = _inputs(seq=SHIPPED_MIN_ROW)
    out, _ = attention.flex_sliding_attention(module, query, key, value, None)
    assert len(ffpa.calls) == 1 and out.shape == (2, SHIPPED_MIN_ROW, 4, HEAD_DIM)


def _batch_inputs(batch: int, seq: int):
    return tuple(
        torch.randn(batch, seq, heads, HEAD_DIM, dtype=torch.bfloat16)
        .transpose(1, 2)
        .as_subclass(CudaLike)
        .requires_grad_()
        for heads in (4, 2, 2)
    )


def _padded_mask(lengths: list[int], seq: int, side: str) -> torch.Tensor:
    """The boolean mask transformers builds for rows of ``lengths`` real tokens padded to ``seq``: causal, and no key in
    the padding."""
    position = torch.arange(seq)
    real = torch.tensor(lengths)[:, None]
    valid = position[None] < real if side == "right" else position[None] >= seq - real
    return (position[:, None] >= position[None, :])[None, None] & valid[:, None, None, :]


@pytest.mark.parametrize("mask", ["none", "causal"])
@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("seq", [1, 2, 3, 100, SHIPPED_MIN_ROW - 1])
def test_a_short_row_of_any_batch_keeps_the_path_below_ffpa(monkeypatch, ffpa, seq, batch, mask):
    monkeypatch.setattr(attention, "_FFPA_MIN_ROW", SHIPPED_MIN_ROW)
    monkeypatch.setenv("HALO_CHUNKED_GLOBAL_BWD", "0")
    stock = object()
    monkeypatch.setattr(attention, "_matmul_global_attention", lambda *args: stock)
    attention_mask = None if mask == "none" else _documents([[0] * seq] * batch)
    query, key, value = _batch_inputs(batch, seq)
    assert attention.flex_sliding_attention(causal_attention(4, 2, HEAD_DIM), query, key, value, attention_mask) == (
        stock,
        None,
    )
    assert ffpa.calls == []


@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("seq", [SHIPPED_MIN_ROW, SHIPPED_MIN_ROW + 1])
def test_a_row_from_the_floor_up_takes_the_kernel_once_for_the_batch(monkeypatch, ffpa, seq, batch):
    monkeypatch.setattr(attention, "_FFPA_MIN_ROW", SHIPPED_MIN_ROW)
    query, key, value = _batch_inputs(batch, seq)
    out, _ = attention.flex_sliding_attention(causal_attention(4, 2, HEAD_DIM), query, key, value, None)
    assert len(ffpa.calls) == 1 and out.shape == (batch, seq, 4, HEAD_DIM)
    torch.testing.assert_close(ffpa.calls[0][1][2], torch.arange(batch + 1, dtype=torch.int32) * seq)


@pytest.mark.parametrize("side", ["right", "left"])
@pytest.mark.parametrize("lengths", [[1, 1, 1], [1, 3, 129], [100, 1, 3]])
def test_a_padded_row_past_the_floor_keeps_the_path_below_ffpa(monkeypatch, ffpa, lengths, side):
    """A short row padded into a long batch has queries in the padding, which no one causal document describes."""
    monkeypatch.setattr(attention, "_FFPA_MIN_ROW", SHIPPED_MIN_ROW)
    monkeypatch.setenv("HALO_CHUNKED_GLOBAL_BWD", "0")
    stock = object()
    monkeypatch.setattr(attention, "_matmul_global_attention", lambda *args: stock)
    seq = SHIPPED_MIN_ROW + 1
    query, key, value = _batch_inputs(len(lengths), seq)
    mask = _padded_mask(lengths, seq, side)
    assert attention.flex_sliding_attention(causal_attention(4, 2, HEAD_DIM), query, key, value, mask) == (stock, None)
    assert ffpa.calls == []


def test_a_packed_row_at_the_floor_hands_its_one_token_documents_to_the_kernel(monkeypatch, ffpa):
    """The floor reads the row's length, not its documents': a row of 128 tokens packing a 1 and a 3 token document
    reaches the kernel with those documents, which no GPU check has run."""
    monkeypatch.setattr(attention, "_FFPA_MIN_ROW", SHIPPED_MIN_ROW)
    row = [0] + [1] * 3 + [2] * (SHIPPED_MIN_ROW - 4)
    query, key, value = _batch_inputs(1, SHIPPED_MIN_ROW)
    attention.flex_sliding_attention(causal_attention(4, 2, HEAD_DIM), query, key, value, _documents([row]))
    assert len(ffpa.calls) == 1
    torch.testing.assert_close(ffpa.calls[0][1][2], torch.tensor([0, 1, 4, SHIPPED_MIN_ROW], dtype=torch.int32))


def test_the_ffpa_target_resolves_only_the_package(monkeypatch, tmp_path, ffpa):
    package = tmp_path / "ffpa_attn"
    package.mkdir()
    (tmp_path / "ffpa_target_neighbor.py").touch()
    (package / "__init__.py").write_text(
        "from importlib.util import find_spec\n"
        "assert find_spec('ffpa_target_neighbor') is None\n"
        "from .kernel import ffpa_attn_varlen_func\n"
    )
    (package / "kernel.py").write_text("def ffpa_attn_varlen_func(query, *args, **kwargs): return query\n")
    monkeypatch.setitem(sys.modules, "ffpa_attn", None)
    monkeypatch.setitem(sys.modules, "ffpa_attn.kernel", None)
    del sys.modules["ffpa_attn.kernel"]
    monkeypatch.setenv("HALO_FFPA_TARGET", str(tmp_path))
    path_before = tuple(sys.path)
    module = causal_attention(4, 2, HEAD_DIM)
    query, key, value = _inputs()
    out, _ = attention.flex_sliding_attention(module, query, key, value, None)

    torch.testing.assert_close(out, query.transpose(1, 2))
    assert tuple(sys.path) == path_before
    assert sys.modules["ffpa_attn"].__file__ == str(package / "__init__.py")
    assert attention.load_ffpa_varlen_kernel() is sys.modules["ffpa_attn.kernel"].ffpa_attn_varlen_func


def test_a_configured_ffpa_target_must_contain_ffpa(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "ffpa_attn", None)
    monkeypatch.setenv("HALO_FFPA_TARGET", str(tmp_path))
    with pytest.raises(ImportError, match="HALO_FFPA_TARGET has no ffpa_attn package"):
        attention.load_ffpa_varlen_kernel()


def test_a_failed_ffpa_import_discards_its_partial_modules(monkeypatch, tmp_path):
    package = tmp_path / "ffpa_attn"
    package.mkdir()
    (package / "__init__.py").write_text("from . import kernel\nraise OSError('load failed')\n")
    (package / "kernel.py").touch()
    monkeypatch.setitem(sys.modules, "ffpa_attn", None)
    monkeypatch.setitem(sys.modules, "ffpa_attn.kernel", None)
    del sys.modules["ffpa_attn.kernel"]
    monkeypatch.setenv("HALO_FFPA_TARGET", str(tmp_path))
    with pytest.raises(OSError, match="load failed"):
        attention.load_ffpa_varlen_kernel()
    assert "ffpa_attn" not in sys.modules
    assert "ffpa_attn.kernel" not in sys.modules


def _ffpa_call(window: int | None = None, head_dim: int = HEAD_DIM, v_head_dim: int = HEAD_DIM, softcap=None):
    return AttentionCall(4, 2, head_dim, v_head_dim, window, HEAD_DIM**-0.5, softcap)


def _one_call_model() -> torch.nn.Module:
    """A model whose layers are whatever the test says, on this implementation."""
    model = torch.nn.Module()
    model.config = SimpleNamespace(_attn_implementation=SDPA_FLEX_SLIDING)
    return model


def test_only_the_wide_global_calls_are_ffpa_calls(monkeypatch):
    """A window, a narrower head, key and value of different widths, or a softcap keeps a call on its own path."""
    wide = _ffpa_call()
    calls = {
        wide,
        _ffpa_call(window=2),
        _ffpa_call(head_dim=256, v_head_dim=256),
        _ffpa_call(v_head_dim=256),
        _ffpa_call(softcap=30.0),
    }
    monkeypatch.setattr(attention, "attention_calls", lambda model: calls)
    assert attention.ffpa_attention_calls(_one_call_model()) == {wide}


def test_the_ffpa_kernel_is_warm_at_load(ffpa, monkeypatch):
    """The entry point is called at load, trained and forward only, so the JIT builds its kernels and loads its library
    before the first long global step rather than inside it."""
    monkeypatch.setattr(attention, "attention_calls", lambda model: {_ffpa_call()})
    warm_flex_sliding_kernels(_one_call_model(), dtype=torch.bfloat16, device=torch.device("cpu"))

    assert len(ffpa.calls) == 2, "the warm-up has to reach the training call and the forward-only one"
    q, k, v, cu_q, cu_k, max_q, max_k = (ffpa.calls[0][0],) + ffpa.calls[0][1]
    seq = 2 * attention._TILE + 3
    assert (q.shape, k.shape, v.shape) == ((seq, 4, HEAD_DIM), (seq, 2, HEAD_DIM), (seq, 2, HEAD_DIM))
    torch.testing.assert_close(cu_q, torch.tensor([0, attention._TILE, seq], dtype=torch.int32))
    assert (max_q, max_k) == (seq - attention._TILE, seq - attention._TILE)
    assert [call[0].requires_grad for call in ffpa.calls] == [True, False]
    assert ffpa.calls[1][2]["softmax_scale"] == pytest.approx(HEAD_DIM**-0.5)


def test_a_load_where_ffpa_cannot_run_warms_nothing(ffpa, monkeypatch):
    """Blackwell keeps these layers on the chunked kernel, so the warm-up asks for no FFPA call there."""
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 0))
    monkeypatch.setattr(attention, "attention_calls", lambda model: {_ffpa_call()})
    warm_flex_sliding_kernels(_one_call_model(), dtype=torch.bfloat16, device=torch.device("cpu"))
    assert ffpa.calls == []


@pytest.mark.parametrize("capability", [(10, 0), (10, 3), (12, 0)], ids=["sm100", "sm103", "sm120"])
def test_an_installed_ffpa_off_hopper_says_so_once(ffpa, monkeypatch, caplog, capability):
    """The judged command installs FFPA on any GPU; off sm_90 its d512 kernels do not run, so the load says once that
    the global layers keep the stock path rather than leaving the lost gain silent."""
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    monkeypatch.setenv("HALO_FFPA_TARGET", "/nonexistent-ffpa-target")
    monkeypatch.setattr(attention, "attention_calls", lambda model: {_ffpa_call()})
    with caplog.at_level(logging.WARNING, logger=attention.logger.name):
        warm_flex_sliding_kernels(_one_call_model(), dtype=torch.bfloat16, device=torch.device("cpu"))
    assert ffpa.calls == []
    warnings = [record.getMessage() for record in caplog.records if "FFPA is off on this GPU" in record.getMessage()]
    assert len(warnings) == 1 and f"{capability[0]}.{capability[1]}" in warnings[0]


def test_hopper_and_an_uninstalled_ffpa_add_no_arch_warning(ffpa, monkeypatch, caplog):
    """sm_90 warms FFPA as before, and a run that never set HALO_FFPA_TARGET (the SMPO row) logs nothing new."""
    monkeypatch.setattr(attention, "attention_calls", lambda model: {_ffpa_call()})
    with caplog.at_level(logging.WARNING, logger=attention.logger.name):
        warm_flex_sliding_kernels(_one_call_model(), dtype=torch.bfloat16, device=torch.device("cpu"))
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (12, 0))
        warm_flex_sliding_kernels(_one_call_model(), dtype=torch.bfloat16, device=torch.device("cpu"))
    assert len(ffpa.calls) == 2, "the Hopper load warms the training and forward-only calls, as today"
    assert "FFPA is off on this GPU" not in caplog.text


def _stock_path(monkeypatch) -> object:
    """The path a call keeps when FFPA is off: every call below returns this one object."""
    monkeypatch.setenv("HALO_CHUNKED_GLOBAL_BWD", "0")
    stock = object()
    monkeypatch.setattr(attention, "_matmul_global_attention", lambda *args: stock)
    return stock


def _unloaded(monkeypatch) -> None:
    """No ``ffpa_attn`` imported yet, as in a process whose first FFPA call is the one under test."""
    monkeypatch.setitem(sys.modules, "ffpa_attn", None)
    monkeypatch.delitem(sys.modules, "ffpa_attn")


def _target_with_package(tmp_path, source: str):
    package = tmp_path / "ffpa_attn"
    package.mkdir()
    (package / "__init__.py").write_text(source)
    return tmp_path


@pytest.mark.parametrize(
    "package_source",
    [
        None,
        "raise OSError('libcutlass: cannot open shared object file')\n",
        "raise RuntimeError('cutlass codegen needs a newer DSL')\n",
        "import module_that_is_not_installed\n",
        "pass\n",
    ],
    ids=["no_package", "os_error", "runtime_error", "missing_dependency", "no_entry_point"],
)
def test_a_target_that_cannot_be_loaded_keeps_the_path_below_with_one_warning(
    monkeypatch, tmp_path, ffpa, caplog, package_source
):
    """A package missing, broken or lacking the entry point warns and falls back; it never ends the run."""
    stock = _stock_path(monkeypatch)
    _unloaded(monkeypatch)
    if package_source is not None:
        _target_with_package(tmp_path, package_source)
    monkeypatch.setenv("HALO_FFPA_TARGET", str(tmp_path))
    loads = []
    real_load = attention.load_ffpa_varlen_kernel
    monkeypatch.setattr(attention, "load_ffpa_varlen_kernel", lambda: loads.append(1) or real_load())
    module = causal_attention(4, 2, HEAD_DIM)
    query, key, value = _inputs()

    with caplog.at_level(logging.WARNING, logger=attention.logger.name):
        results = [attention.flex_sliding_attention(module, query, key, value, None) for _ in range(3)]

    assert results == [(stock, None)] * 3
    warnings = [record.getMessage() for record in caplog.records if "FFPA could not be loaded" in record.getMessage()]
    assert len(warnings) == 1 and str(tmp_path) in warnings[0] and "stock attention path" in warnings[0]
    assert loads == [1], "a target that failed is not imported again on every layer of every step"
    if package_source != "pass\n":
        assert "ffpa_attn" not in sys.modules, "a failed import leaves no partial package behind"


def test_a_target_beside_an_already_imported_ffpa_keeps_the_path_below(monkeypatch, tmp_path, ffpa, caplog):
    """The stub stands for an ``ffpa_attn`` imported from elsewhere, which a configured target refuses to reuse."""
    stock = _stock_path(monkeypatch)
    sys.modules["ffpa_attn"].__file__ = "/elsewhere/ffpa_attn/__init__.py"
    monkeypatch.setenv("HALO_FFPA_TARGET", str(tmp_path))
    module = causal_attention(4, 2, HEAD_DIM)
    query, key, value = _inputs()
    with caplog.at_level(logging.WARNING, logger=attention.logger.name):
        assert attention.flex_sliding_attention(module, query, key, value, None) == (stock, None)
    assert "loaded outside HALO_FFPA_TARGET" in caplog.text
    assert ffpa.calls == []


def test_a_failed_target_does_not_block_a_working_one(monkeypatch, tmp_path, ffpa):
    stock = _stock_path(monkeypatch)
    _unloaded(monkeypatch)
    broken, working = tmp_path / "broken", tmp_path / "working"
    broken.mkdir()
    working.mkdir()
    _target_with_package(working, "def ffpa_attn_varlen_func(query, *args, **kwargs): return query\n")
    module = causal_attention(4, 2, HEAD_DIM)
    query, key, value = _inputs()

    monkeypatch.setenv("HALO_FFPA_TARGET", str(broken))
    assert attention.flex_sliding_attention(module, query, key, value, None) == (stock, None)
    monkeypatch.setenv("HALO_FFPA_TARGET", str(working))
    out, _ = attention.flex_sliding_attention(module, query, key, value, None)
    torch.testing.assert_close(out, query.transpose(1, 2))


def test_a_load_with_a_broken_target_warms_nothing_and_does_not_raise(monkeypatch, tmp_path, ffpa, caplog):
    """The load-time warm-up is where a bad target would first be imported: it ends there with a warning, not a crash."""
    _unloaded(monkeypatch)
    monkeypatch.setenv("HALO_FFPA_TARGET", str(tmp_path))
    monkeypatch.setattr(attention, "attention_calls", lambda model: {_ffpa_call()})
    with caplog.at_level(logging.WARNING, logger=attention.logger.name):
        warm_flex_sliding_kernels(_one_call_model(), dtype=torch.bfloat16, device=torch.device("cpu"))
    assert ffpa.calls == []
    assert caplog.text.count("FFPA could not be loaded") == 1


def _kernel_that_fails_at_launch(monkeypatch, error: Exception) -> list[int]:
    """An importable FFPA whose kernel raises at its first launch: the JIT or launch error of a bad build, which the
    load-time warm-up meets before any run's call does. The list counts the launch attempts."""
    attempts: list[int] = []

    def kernel(*args, **kwargs):
        attempts.append(1)
        raise error

    monkeypatch.setattr(attention, "load_ffpa_varlen_kernel", lambda: kernel)
    return attempts


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("the cutlass JIT build failed at the first launch"),
        OSError("libffpa_attn.so: cannot open shared object file"),
    ],
    ids=["jit_error", "launch_error"],
)
def test_a_warmup_launch_failure_turns_ffpa_off_for_the_process(monkeypatch, ffpa, caplog, error):
    """A package that imports but cannot JIT or launch ends the load-time warm-up with one WARNING instead of raising
    through model load: FFPA is off for the process, and a later call takes the path the base takes."""
    attempts = _kernel_that_fails_at_launch(monkeypatch, error)
    calls = {_ffpa_call(), AttentionCall(8, 2, HEAD_DIM, HEAD_DIM, None, HEAD_DIM**-0.5, None)}
    monkeypatch.setattr(attention, "attention_calls", lambda model: calls)
    with caplog.at_level(logging.WARNING, logger=attention.logger.name):
        warm_flex_sliding_kernels(_one_call_model(), dtype=torch.bfloat16, device=torch.device("cpu"))
    warnings = [
        record.getMessage() for record in caplog.records if "FFPA is off for this process" in record.getMessage()
    ]
    assert len(warnings) == 1, "one WARNING for the whole process, whatever the number of wide global calls"
    assert type(error).__name__ in warnings[0] and "stock attention path" in warnings[0]
    assert attempts == [1], "a kernel that failed the warm-up is not launched again on the next wide global call"
    stock = _stock_path(monkeypatch)
    module = causal_attention(4, 2, HEAD_DIM)
    query, key, value = _inputs()
    assert attention.flex_sliding_attention(module, query, key, value, None) == (stock, None)
    assert attempts == [1], "the dispatch checks the process flag before it reaches the kernel"


def test_a_working_warmup_leaves_the_process_gate_as_it_is(ffpa, monkeypatch):
    """A kernel that launches leaves the flag unset: the warm-up runs both of its calls and the dispatch still takes
    FFPA, exactly as it does today."""
    monkeypatch.setattr(attention, "attention_calls", lambda model: {_ffpa_call()})
    warm_flex_sliding_kernels(_one_call_model(), dtype=torch.bfloat16, device=torch.device("cpu"))
    assert attention._ffpa_launch_failed is False
    assert len(ffpa.calls) == 2, "the training call and the forward-only one, as today"
    module = causal_attention(4, 2, HEAD_DIM)
    query, key, value = _inputs()
    attention.flex_sliding_attention(module, query, key, value, None)
    assert len(ffpa.calls) == 3, "a call the gate admits still takes the kernel"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
