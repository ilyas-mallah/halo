#!/usr/bin/env python
"""Codegen guards for the fused gate input's message stride (build B1), no GPU. The kernels' two reductions sum
``BLOCK`` fp32 squares (and products) per row, and the order of that sum follows the blocked layout Triton's coalescing
pass picks: it gives every ``tt.load`` the widest contiguity its pointer's divisibility allows and the whole loop takes the
widest one. A ``message_stride`` argument specialized on divisibility by 16 lets the message loads claim four elements
per thread where the old ``row * hidden`` base (``hidden`` is ``do_not_specialize``) allows two, which regroups the sum
and moves the gradient by an fp32 ulp (the H200 dump compare of ``ink2-fusion-low``). These tests read the specialization
and the offline sm90 compile; neither the interpreter nor an fp32 comparison on CPU can see the layout or fp contraction.
"""

import os
import re
import shutil

import pytest
import torch
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, make_backend
from triton.compiler import compile as triton_compile
from triton.runtime.jit import create_function_from_signature

from halo.kernels import gate_input

_TARGET = GPUTarget("cuda", 90, 32)
_ROWS, _HIDDEN = 8, 2304
_STRIDES = (_HIDDEN, 4 * _HIDDEN, 4 * _HIDDEN + 1, 1)
_PTXAS = shutil.which("ptxas") or "/usr/local/cuda/bin/ptxas"
_BLOCKED = re.compile(r"sizePerThread = \[(\d+)\]")


@triton.jit
def _specialized_control(ptr, stride, BLOCK: tl.constexpr):
    tl.store(ptr + tl.program_id(0) * stride + tl.arange(0, BLOCK), 0.0)


def _meta(dtype, *shape):
    return torch.empty(*shape, dtype=dtype, device="meta")


def _fwd_args(stride):
    x = _meta(torch.float32, _ROWS, _HIDDEN)
    return (x, x, _meta(torch.bfloat16, _ROWS, 2 * _HIDDEN), _meta(torch.float32, _ROWS, 2), _HIDDEN, stride, 1e-6)


def _bwd_args(stride):
    x = _meta(torch.float32, _ROWS, _HIDDEN)
    grad = _meta(torch.bfloat16, _ROWS, 2 * _HIDDEN)
    return (grad, x, x, _meta(torch.float32, _ROWS, 2), x, x, _HIDDEN, stride)


_KERNELS = [
    pytest.param(gate_input._gate_input_fwd_kernel, _fwd_args, id="forward"),
    pytest.param(gate_input._gate_input_bwd_kernel, _bwd_args, id="backward"),
]


def _bind(kernel, args, **constexprs):
    backend = make_backend(_TARGET)
    binder = create_function_from_signature(kernel.signature, kernel.params, backend)
    bound, specialization, options = binder(*args, **constexprs)
    return backend, bound, specialization, options


def _stride_specialization(kernel, args, stride):
    *_, specialization, _ = _bind(kernel, args(stride), BLOCK=512)
    return specialization[kernel.arg_names.index("message_stride")]


@pytest.mark.parametrize(("kernel", "args"), _KERNELS)
def test_the_message_stride_is_launched_unspecialized(kernel, args):
    assert {_stride_specialization(kernel, args, stride) for stride in _STRIDES} == {("i32", None)}


def test_the_specialization_read_sees_a_divisibility_hint_where_there_is_one():
    seen = {
        stride: _bind(_specialized_control, (_meta(torch.float32, 8), stride), BLOCK=512)[2][1]
        for stride in (4 * _HIDDEN, 4 * _HIDDEN + 1)
    }
    assert seen == {4 * _HIDDEN: ("i32", "D"), 4 * _HIDDEN + 1: ("i32", "")}


@pytest.mark.skipif(
    not os.path.exists(_PTXAS), reason="the offline sm90 compile needs ptxas (the halo:hopper image's)"
)
@pytest.mark.parametrize(("kernel", "args"), _KERNELS)
def test_the_compute_layout_stays_at_the_width_of_the_unspecialized_row_base(kernel, args, tmp_path, monkeypatch):
    monkeypatch.setenv("TRITON_PTXAS_PATH", _PTXAS)
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    backend, bound, specialization, options = _bind(kernel, args(4 * _HIDDEN), BLOCK=512)
    options, signature, constexprs, attrs = kernel._pack_args(backend, {}, bound, specialization, options)
    compiled = triton_compile(
        ASTSource(kernel, signature, constexprs, attrs), target=_TARGET, options=options.__dict__
    )
    widths = {int(width) for width in _BLOCKED.findall(compiled.asm["ttgir"])}
    assert max(widths) == 2, f"sizePerThread {sorted(widths)}: the reduction order moved off the pre-B1 kernels'"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
