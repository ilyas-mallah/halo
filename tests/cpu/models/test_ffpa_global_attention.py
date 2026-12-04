#!/usr/bin/env python
"""FFPA takes Gemma 4's 512-wide causal global layers on Hopper: the packed arguments it receives, the layer's scale,
the autocast dtype, and every guard that keeps a call on the path it takes today."""

import sys

import pytest
import torch

from halo.models.attention import sdpa_flex_sliding as attention
from tests.common.attention_stubs import causal_attention, install_ffpa_stub
from tests.common.fake_cuda import CudaLike

HEAD_DIM = 512


@pytest.fixture
def ffpa(monkeypatch):
    """Hopper, and ``ffpa_attn`` importable, over the tensors here standing in for CUDA ones."""
    monkeypatch.delenv("HALO_FFPA_TARGET", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (9, 0))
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
    torch.testing.assert_close(query.grad, torch.ones_like(query), rtol=0, atol=0)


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
    kwargs = {
        "window": {"sliding_window": 2},
        "noncausal": {"is_causal": False},
        "dropout": {"dropout": 0.1},
        "sinks": {"s_aux": torch.zeros(4)},
    }.get(guard, {})
    assert attention.flex_sliding_attention(module, query, key, value, mask, **kwargs) == (stock, None)
    assert ffpa.calls == []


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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
