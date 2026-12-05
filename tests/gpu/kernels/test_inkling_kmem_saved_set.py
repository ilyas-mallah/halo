#!/usr/bin/env python
"""Inkling-2-Mini's saved-set changes on CUDA, with the real kernels: the grouped GEMM saving only what its frozen weight
needs (``HALO_GROUPED_MM_MIN_SAVE``), the shared message read (``HALO_INKLING2_SHARED_MESSAGE_READ``) and the expert
output recompute (``HALO_MOE_EXPERT_OUTPUT_RECOMPUTE``). Each check runs the switch on and off, compares outputs and
gradients, and sums the bytes autograd saves, as ``scripts/profiling/saved_tensor_census.py`` does on CPU, so one run
prices each change on the card the census prices it in tensors."""

from collections.abc import Callable

import torch

import halo.kernels.grouped_mm as grouped_mm_module
import halo.models.families.inkling2_message_read as message_read
from halo.kernels.fused_glu import GluCombine
from halo.kernels.grouped_mm import grouped_mm
from halo.kernels.moe_expert_combine import MoEGluDownUnpermute
from halo.kernels.moe_permute import MoEWeightedUnpermute, build_inv_map
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

# Inkling-2-Mini's expert widths at the rows of a 4096 token micro-batch.
EXPERTS, HIDDEN, INTERMEDIATE, TOKENS, TOP_K = 8, 2304, 1152, 4096, 8
ROWS = TOKENS * TOP_K
MIB = 1 << 20


def _saved_bytes(fn: Callable[[], torch.Tensor], parameters=()) -> tuple[torch.Tensor, int]:
    """``fn()`` and the bytes of the distinct storages autograd saved during it, the parameters' left out."""
    skip = {p.untyped_storage().data_ptr() for p in parameters}
    seen: dict[int, int] = {}

    def pack(tensor):
        storage = tensor.untyped_storage()
        if storage.data_ptr() not in skip:
            seen[storage.data_ptr()] = storage.nbytes()
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        out = fn()
    return out, sum(seen.values())


def _routing():
    generator = torch.Generator(device="cuda").manual_seed(0)
    experts = torch.randint(0, EXPERTS, (TOKENS, TOP_K), device="cuda", generator=generator)
    sorted_token_idx = torch.argsort(experts.flatten(), stable=True) // TOP_K
    offs = torch.cumsum(torch.bincount(experts.flatten(), minlength=EXPERTS), 0).to(torch.int32)
    return sorted_token_idx, offs, build_inv_map(sorted_token_idx, TOKENS, TOP_K)


def _bf16(*shape, seed: int, scale: float = 1.0) -> torch.Tensor:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(*shape, device="cuda", generator=generator) * scale).to(torch.bfloat16)


def test_grouped_mm_min_save_is_bit_identical_and_keeps_the_activations_out():
    _, offs, _ = _routing()
    weight = _bf16(EXPERTS, HIDDEN, INTERMEDIATE, seed=1, scale=0.02)
    upstream = _bf16(ROWS, INTERMEDIATE, seed=2)
    results = {}
    for min_save in (False, True):
        grouped_mm_module._GROUPED_MM_MIN_SAVE = min_save
        mat_a = _bf16(ROWS, HIDDEN, seed=3).requires_grad_()
        out, saved = _saved_bytes(lambda: grouped_mm(mat_a, weight, offs=offs), parameters=[weight])
        out.backward(upstream)
        results[min_save] = (out.detach(), mat_a.grad, saved)
    grouped_mm_module._GROUPED_MM_MIN_SAVE = True
    assert torch.equal(results[False][0], results[True][0])
    assert torch.equal(results[False][1], results[True][1])
    log(f"grouped_mm saved: save both {results[False][2] / MIB:.1f} MiB, minimal {results[True][2] / MIB:.1f} MiB")
    assert results[False][2] - results[True][2] == ROWS * HIDDEN * 2


def test_expert_output_recompute_forward_is_bit_identical_and_saves_the_expert_output_less():
    sorted_token_idx, offs, inv_map = _routing()
    down = _bf16(EXPERTS, INTERMEDIATE, HIDDEN, seed=4, scale=0.02)
    grad_out = _bf16(TOKENS, HIDDEN, seed=5)
    glu = GluCombine.silu().packed

    def unfused(gate_up, weights):
        return MoEWeightedUnpermute.apply(
            grouped_mm(glu(gate_up), down, offs=offs).contiguous(), weights, sorted_token_idx, inv_map
        )

    def fused(gate_up, weights):
        return MoEGluDownUnpermute.apply(gate_up, down, offs, weights, sorted_token_idx, inv_map, glu)

    results = {}
    for name, path in (("unfused", unfused), ("fused", fused)):
        gate_up = _bf16(ROWS, 2 * INTERMEDIATE, seed=6).requires_grad_()
        weights = (torch.rand(ROWS, device="cuda", generator=torch.Generator(device="cuda").manual_seed(7))).to(
            torch.bfloat16
        )
        weights.requires_grad_()
        out, saved = _saved_bytes(lambda: path(gate_up, weights), parameters=[down])
        out.backward(grad_out)
        results[name] = (out.detach(), gate_up.grad.float(), weights.grad.float(), saved)
    assert torch.equal(results["unfused"][0], results["fused"][0])
    for index, label in ((1, "gate_up"), (2, "router weight")):
        error = (results["fused"][index] - results["unfused"][index]).norm() / results["unfused"][index].norm()
        log(f"expert output recompute, {label} gradient against the unfused path: relative difference {error:.2e}")
        assert error < 5e-2
    freed = results["unfused"][3] - results["fused"][3]
    log(f"expert output recompute saved {freed / MIB:.1f} MiB less, arithmetic {ROWS * HIDDEN * 2 / MIB:.1f} MiB")
    assert freed >= ROWS * HIDDEN * 2


def _tiny_loop_model(shared: bool):
    message_read._SHARED_MESSAGE_READ = shared
    torch.manual_seed(0)
    apply_inkling2_patches()
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).cuda().to(torch.bfloat16)
    excite_messages(model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    return model.train()


def test_shared_message_read_is_bit_identical_and_lowers_the_checkpointed_forward():
    ids = torch.randint(
        0,
        TINY_INKLING2_LOOP_TEXT["vocab_size"],
        (2, 64),
        device="cuda",
        generator=torch.Generator(device="cuda").manual_seed(1),
    )
    results = {}
    for shared in (False, True):
        model = _tiny_loop_model(shared)
        out, saved = _saved_bytes(lambda: model(input_ids=ids, labels=ids).loss, parameters=model.parameters())
        out.backward()
        results[shared] = (out.detach(), {n: p.grad for n, p in model.named_parameters() if p.grad is not None}, saved)
    message_read._SHARED_MESSAGE_READ = True
    assert torch.equal(results[False][0], results[True][0])
    assert results[False][1].keys() == results[True][1].keys()
    for name, grad in results[False][1].items():
        assert torch.equal(grad, results[True][1][name]), name
    log(f"checkpointed forward saved: eager read {results[False][2]} B, shared read {results[True][2]} B")
    assert results[True][2] < results[False][2]


@gpu_test_main(exact_world_size=1, prefix="inkling_kmem_saved_set", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(
        checks, "grouped_mm_min_save", test_grouped_mm_min_save_is_bit_identical_and_keeps_the_activations_out
    )
    record_check(
        checks,
        "expert_output_recompute",
        test_expert_output_recompute_forward_is_bit_identical_and_saves_the_expert_output_less,
    )
    record_check(
        checks, "shared_message_read", test_shared_message_read_is_bit_identical_and_lowers_the_checkpointed_forward
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
