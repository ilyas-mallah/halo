"""The GLU plus down projection with the activation recomputed in backward, against the stock pair of Functions that
saves it: output, every gradient and the bytes autograd keeps. Run with ``TRITON_INTERPRET=1`` set before Triton is
imported, with the kernel branch forced on CPU tensors by :func:`kernels_on`."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from itertools import product
from unittest import mock

import torch
import torch.nn.functional as F

from halo.kernels import fused_glu
from halo.kernels.fused_glu import GluCombine
from halo.kernels.grouped_mm import grouped_mm
from tests.common.expert_bias_fold_reference import nearest_bf16_casts
from tests.common.grouped_gemm_layers import gemm_layer, routed_receive

ROWS, WIDTH, HIDDEN, EXPERTS = 37, 40, 24, 3
# gptoss is the row's combine, silu the plain one; tanh-GELU calls libdevice, which the interpreter lacks.
COMBINES = {"gptoss": GluCombine.gptoss(1.702, 7.0), "silu": GluCombine.silu(), "gelu_tanh": GluCombine.gelu_tanh()}
KERNEL_COMBINES = ("gptoss", "silu")
DTYPES = {"fp64": torch.float64, "fp32": torch.float32, "bf16": torch.bfloat16}
# Which operands take a gradient: all, a frozen down projection, frozen halves (a frozen router and tokens).
TRAINABLE = {"all": (True, True, True), "frozen_weight": (True, True, False), "frozen_halves": (False, False, True)}


def loop_grouped_mm(mat_a, mat_b, offs=None, bias=None, out_dtype=None):
    """``F.grouped_mm`` in float64, for the dtype torch's kernel refuses: ``[T, K] x [E, K, N]`` and, for a weight
    gradient, ``[K, T] x [T, N] -> [E, K, N]``."""
    ends = [0, *offs.tolist()]
    if mat_b.dim() == 3:
        return torch.cat([mat_a[lo:hi] @ mat_b[e] for e, (lo, hi) in enumerate(zip(ends, ends[1:], strict=False))])
    return torch.stack([mat_a[:, lo:hi] @ mat_b[lo:hi] for lo, hi in zip(ends, ends[1:], strict=False)])


@contextmanager
def kernels_on() -> Iterator[None]:
    """The GLU's Triton kernels on CPU tensors, as a CUDA tensor runs them; the interpreter executes them."""
    with mock.patch.object(fused_glu, "_glu_kernels_apply", lambda t: True), nearest_bf16_casts():
        yield


def operands(dtype: torch.dtype, seed: int, rows: int = ROWS) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)

    def draw(*shape: int, scale: float = 3.0) -> torch.Tensor:
        return (torch.randn(*shape, generator=generator) * scale).to(dtype)

    ends = torch.tensor([rows // 3, 2 * rows // 3, rows], dtype=torch.int32)
    return {
        "gate": draw(rows, WIDTH),
        "up": draw(rows, WIDTH),
        "gate_bias": draw(EXPERTS, WIDTH),
        "up_bias": draw(EXPERTS, WIDTH),
        "weight": draw(EXPERTS, WIDTH, HIDDEN, scale=0.5),
        "offs": ends,
        "expert_ids": torch.repeat_interleave(
            torch.arange(EXPERTS), torch.diff(ends, prepend=torch.zeros(1, dtype=torch.int32)).long()
        ),
        "grad": draw(rows, HIDDEN, scale=1.0),
    }


def _leaves(ops: dict[str, torch.Tensor], trainable: tuple[bool, bool, bool], biased: bool):
    halves_grad, bias_grad, weight_grad = trainable[0], trainable[1], trainable[2]
    leaves = {
        "gate": ops["gate"].clone().requires_grad_(halves_grad),
        "up": ops["up"].clone().requires_grad_(halves_grad),
        "weight": ops["weight"].clone().requires_grad_(weight_grad),
    }
    if biased:
        leaves["gate_bias"] = ops["gate_bias"].clone().requires_grad_(bias_grad)
        leaves["up_bias"] = ops["up_bias"].clone().requires_grad_(bias_grad)
    return leaves


def run(combine: GluCombine, ops: dict[str, torch.Tensor], trainable, biased: bool, *, recompute: bool):
    """Output and gradients of the stock pair (the combine, its cast, the grouped GEMM) or the recomputing Function."""
    leaves = _leaves(ops, trainable, biased)
    folded = (leaves["gate_bias"], leaves["up_bias"], ops["expert_ids"]) if biased else ()
    weight, offs = leaves["weight"], ops["offs"]
    if recompute:
        out = combine.then_grouped_mm(leaves["gate"], leaves["up"], weight, offs, *folded)
    else:
        act = (
            combine.with_expert_bias(leaves["gate"], leaves["up"], *folded)
            if biased
            else combine(leaves["gate"], leaves["up"])
        )
        out = grouped_mm(act.to(weight.dtype), weight, offs=offs)
    if out.requires_grad:
        out.backward(ops["grad"].to(out.dtype))
    return {"out": out.detach(), **{name: leaf.grad for name, leaf in leaves.items()}}


def _same(label: str, stock: dict, recomputed: dict) -> list[str]:
    found = [f"{label}: grads {sorted(stock)} vs {sorted(recomputed)}"] if stock.keys() != recomputed.keys() else []
    for name in stock.keys() & recomputed.keys():
        a, b = stock[name], recomputed[name]
        if (a is None) != (b is None) or (a is not None and not torch.equal(a, b)):
            found.append(f"{label} {name}")
    return found


def eager_mismatches() -> list[str]:
    """The eager combine over every dtype, combine, trainable set and bias form: bit for bit."""
    found = []
    with mock.patch.object(F, "grouped_mm", loop_grouped_mm):
        for (dtype_name, dtype), (combine_name, combine), (set_name, trainable), biased in product(
            DTYPES.items(), COMBINES.items(), TRAINABLE.items(), (False, True)
        ):
            ops = operands(dtype, 7)
            label = f"eager {dtype_name} {combine_name} {set_name} bias={biased}"
            found += _same(
                label,
                run(combine, ops, trainable, biased, recompute=False),
                run(combine, ops, trainable, biased, recompute=True),
            )
    return found


def kernel_mismatches() -> list[str]:
    """The Triton kernels (interpreted) over the row's dtypes, combines, trainable sets and bias forms: bit for bit."""
    found = []
    with kernels_on():
        for (dtype_name, dtype), combine_name, (set_name, trainable), biased in product(
            [(n, d) for n, d in DTYPES.items() if n != "fp64"], KERNEL_COMBINES, TRAINABLE.items(), (False, True)
        ):
            combine, ops = COMBINES[combine_name], operands(dtype, 11)
            label = f"kernel {dtype_name} {combine_name} {set_name} bias={biased}"
            found += _same(
                label,
                run(combine, ops, trainable, biased, recompute=False),
                run(combine, ops, trainable, biased, recompute=True),
            )
    return found


def _saved_bytes(fn) -> tuple[int, list[tuple[tuple[int, ...], torch.dtype, int]]]:
    """Bytes of the distinct storages autograd saves while ``fn`` builds its graph, and each saved tensor."""
    seen: dict[int, int] = {}
    tensors = []

    def pack(t: torch.Tensor):
        storage = t.untyped_storage()
        seen[storage.data_ptr()] = storage.nbytes()
        tensors.append((tuple(t.shape), t.dtype, storage.nbytes()))
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        fn()
    return sum(seen.values()), tensors


def saved_bytes_findings() -> list[str]:
    """The recompute keeps exactly one ``[rows, width]`` activation less than the stock pair, bias folded or not."""
    found = []
    with kernels_on():
        for dtype_name, biased in product(("bf16", "fp32"), (False, True)):
            dtype = DTYPES[dtype_name]
            ops = operands(dtype, 3)
            combine = COMBINES["gptoss"]
            measured = []
            for recompute in (False, True):
                leaves = _leaves(ops, TRAINABLE["all"], biased)
                folded = (leaves["gate_bias"], leaves["up_bias"], ops["expert_ids"]) if biased else ()

                def build(leaves=leaves, folded=folded, recompute=recompute):
                    if recompute:
                        return combine.then_grouped_mm(
                            leaves["gate"], leaves["up"], leaves["weight"], ops["offs"], *folded
                        )
                    act = (
                        combine.with_expert_bias(leaves["gate"], leaves["up"], *folded)
                        if biased
                        else combine(leaves["gate"], leaves["up"])
                    )
                    return grouped_mm(act, leaves["weight"], offs=ops["offs"])

                measured.append(_saved_bytes(build)[0])
            expected = ROWS * WIDTH * dtype.itemsize
            if measured[0] - measured[1] != expected:
                found.append(
                    f"saved {dtype_name} bias={biased}: stock {measured[0]} recompute {measured[1]} want diff {expected}"
                )
    return found


def random_receive(layer, rows_per_expert: int, seed: int = 0, scale: float = 8.0):
    """:func:`tests.common.grouped_gemm_layers.routed_receive` with drawn tokens, so the halves reach the clamps."""
    tokens, experts, weights, counts = routed_receive(layer, rows_per_expert)
    drawn = torch.randn(tokens.shape, generator=torch.Generator().manual_seed(seed)) * scale
    return drawn.to(torch.bfloat16).requires_grad_(True), experts, weights, counts


def layer_saved_bytes_findings() -> list[str]:
    """Through the real GptOss layer on the kernel branch, switched on it keeps exactly the combined activation's bytes
    less for backward than switched off, bias folded or not, and ``HALO_EP_RECOMPUTE_EXPERT_ACT=0`` keeps the stock."""
    found = []
    with kernels_on():
        for layout, fold in product(("ep1", "ep2"), ("0", "1")):
            measured = {}
            for knob in ("0", "1"):
                with mock.patch.dict(
                    "os.environ", {"HALO_EP_FOLD_EXPERT_BIAS": fold, "HALO_EP_RECOMPUTE_EXPERT_ACT": knob}
                ):
                    layer = gemm_layer("gpt_oss", layout, "defaults")
                tokens, experts, weights, counts = random_receive(layer, 64)
                measured[knob] = _saved_bytes(
                    lambda: layer._compute_experts(tokens, experts, weights, torch.bfloat16, recv_counts=counts)
                )[0]
            width = layer.down_proj.shape[1]
            expected = tokens.shape[0] * layer.top_k * width * torch.bfloat16.itemsize
            if measured["0"] - measured["1"] != expected:
                found.append(
                    f"layer {layout} fold={fold}: off {measured['0']} on {measured['1']} want diff {expected}"
                )
    return found
