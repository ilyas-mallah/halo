#!/usr/bin/env python
"""Saved-tensor census of an Inkling-2-Mini forward on CPU: what autograd keeps for the backward, per layer call and per
tensor role, from ``torch.autograd.graph.saved_tensors_hooks`` over the whole forward of a model with the release's
structure (24 layers, layers 6-17 looped three times, blocks of six, LoRA r16 on the attention, every expert frozen).

Without ``--checkpoint`` the census prices the saved set of an unchecked call, the bytes the call plan's lever K spends
per call. With it every layer call runs under a reentrant checkpoint and the census prices the floor: what each call
keeps while its layer is recomputed (its inputs) and what the model keeps outside the layers (the message read).

Storage is counted once, charged to the first call that saves it, so a tensor two nodes save or two calls share is one
entry; parameters are left out. Roles come from the module scope and the custom autograd function that saved the
tensor. The grouped GEMM runs a CPU stand-in with the kernel's operand contract. ``--cuda-save-sets`` turns the fused
activation and gate kernels' CUDA predicates on under the Triton interpreter, so the expert activation and the
message gates save what those kernels save on a GPU, at the cost of minutes. Attention stays on CPU eager, so its
entries are not the FlexAttention save set, and the norms and convolutions keep their eager chains.

    python scripts/profiling/saved_tensor_census.py --dims mini --tokens 32 [--checkpoint] [--cuda-save-sets]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from contextlib import ExitStack
from unittest.mock import patch

# The interpreter runs the fused kernels on CPU tensors; it has to be on before Triton is imported.
if "--cuda-save-sets" in sys.argv:
    os.environ.setdefault("TRITON_INTERPRET", "1")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402
from torch.utils.checkpoint import CheckpointFunction  # noqa: E402
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig  # noqa: E402
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM  # noqa: E402

from halo.distributed.expert_parallel import config as ep_config_module  # noqa: E402
from halo.distributed.expert_parallel.config import EPConfig  # noqa: E402
from halo.distributed.expert_parallel.parallelize import apply_ep_layers  # noqa: E402
from halo.kernels._rowwise import Rowwise  # noqa: E402
from halo.kernels.grouped_mm import _GroupedMMFunction  # noqa: E402
from halo.kernels.moe_expert_combine import MoEGluDownUnpermute  # noqa: E402
from halo.kernels.moe_permute import MoEGatherPermute, MoEWeightedUnpermute  # noqa: E402
from halo.models.families import inkling2 as inkling2_patches  # noqa: E402
from halo.runtime.ranks import get_global_rank  # noqa: E402

# The release's layer structure, which both widths keep.
STRUCTURE = {
    "num_hidden_layers": 24,
    "n_layers_per_attn_res_block": 6,
    "loop_layer_index_start": 6,
    "loop_layer_index_end": 18,
    "loop_num_passes": 3,
}
LAYER_CALLS = 48
LOOPED_CALLS = range(18, 42)  # passes 2 and 3 of layers 6-17, the calls that receive messages
DIMS = {
    "mini": {
        "hidden_size": 2304,
        "moe_intermediate_size": 1152,
        "num_attention_heads": 24,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "swa_num_attention_heads": 24,
        "swa_num_key_value_heads": 8,
        "swa_head_dim": 128,
        "sliding_window_size": 1024,
        "rel_extent": 1024,
        "d_rel": 16,
        "num_experts_per_tok": 8,
        "n_routed_experts": 8,  # saved activations do not scale with the expert count; the release has 128
        "vocab_size": 512,
        "unpadded_vocab_size": 512,
        "loop_gate_rank": 64,
    },
    "tiny": {
        "hidden_size": 128,
        "moe_intermediate_size": 64,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "swa_num_attention_heads": 4,
        "swa_num_key_value_heads": 2,
        "swa_head_dim": 32,
        "sliding_window_size": 16,
        "rel_extent": 16,
        "d_rel": 4,
        "num_experts_per_tok": 8,
        "n_routed_experts": 8,
        "vocab_size": 512,
        "unpadded_vocab_size": 512,
        "loop_gate_rank": 8,
    },
}
LORA_TARGETS = r".*layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"
# The predicates that keep Inkling's fused kernels off CPU tensors, in the patches' namespace.
CUDA_PREDICATES = ("supports_fused_softcapped_swiglu", "supports_fused_gate_lerp")
CUSTOM_FUNCTIONS = (
    _GroupedMMFunction,
    MoEGatherPermute,
    MoEWeightedUnpermute,
    MoEGluDownUnpermute,
    Rowwise,
    CheckpointFunction,
)
CHECKPOINT_INPUTS = ("checkpoint input: hidden states", "checkpoint input: block states", "checkpoint input: messages")

_EXPERT_BLOCK = re.compile(r"\.layers\.\d+\.mlp(\.|$)")
_ROUTER = re.compile(r"\.layers\.\d+\.mlp\.gate(\.|$)")
_BLOCK_READ = re.compile(r"\.(attention_input|mlp_input)(\.|$)")


def reference_grouped_mm(mat_a, mat_b, offs=None):
    """``F.grouped_mm`` on CPU: matching dtypes and int32 offsets, as the kernel requires."""
    if mat_a.dtype != mat_b.dtype:
        raise RuntimeError(f"grouped_mm requires matching operand dtypes, got {mat_a.dtype} vs {mat_b.dtype}")
    assert offs is not None and offs.dtype == torch.int32
    ends = offs.tolist()
    spans = list(zip([0, *ends[:-1]], ends, strict=True))
    return torch.cat([mat_a[start:end] @ mat_b[group] for group, (start, end) in enumerate(spans)], dim=0)


class Census:
    """Records every tensor autograd saves during a forward, with the layer call it belongs to and what saved it."""

    def __init__(self, parameter_storages: set[int]):
        self.parameter_storages = parameter_storages
        self.call = -1  # the layer call in progress; a message read counts toward the call it feeds
        self.message_call: int | None = None
        self.scopes: list[str] = []
        self.ops: list[str] = []
        self.argument = -1
        self.entries: list[dict] = []
        self.seen: set[int] = set()

    def attach(self, model) -> list:
        """Forward hooks on the layers (the call counter), the message read and every named module (the scope)."""
        handles = [layer.register_forward_pre_hook(self._enter_layer) for layer in model.model.layers]
        handles.append(model.model.message_input.register_forward_pre_hook(self._enter_message))
        for name, module in model.named_modules():
            if name:
                handles.append(module.register_forward_pre_hook(lambda _m, _a, name=name: self.scopes.append(name)))
                handles.append(module.register_forward_hook(self._leave_scope))
        return handles

    def _leave_scope(self, *_) -> None:
        self.scopes.pop()  # returns nothing: a forward hook's value would replace the module's output

    def _enter_layer(self, *_) -> None:
        self.call += 1

    def _enter_message(self, *_) -> None:
        self.message_call = self.call + 1

    def wrap_apply(self, function_class, stack: ExitStack) -> None:
        original = function_class.apply

        def apply(*args, **kwargs):
            self.argument = -1
            self.ops.append(function_class.__name__)
            try:
                return original(*args, **kwargs)
            finally:
                self.ops.pop()

        stack.enter_context(patch.object(function_class, "apply", staticmethod(apply)))

    def pack(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.ops and self.ops[-1] == "CheckpointFunction":
            self.argument += 1  # the checkpoint saves its tensor inputs in argument order
        storage = tensor.untyped_storage()
        pointer = storage.data_ptr()
        if pointer in self.parameter_storages or pointer in self.seen or storage.nbytes() == 0:
            return tensor
        self.seen.add(pointer)
        scope = self.scopes[-1] if self.scopes else ""
        self.entries.append(
            {
                "call": self.message_call if scope.startswith("model.message_input") else self.call,
                "scope": scope,
                "op": self.ops[-1] if self.ops else "",
                "argument": self.argument,
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype).removeprefix("torch."),
                "bytes": storage.nbytes(),
            }
        )
        return tensor


def role_of(entry: dict, tokens: int, hidden: int, width: int, top_k: int) -> str:
    """A short role for the headline table; the full list keeps scope, op, shape and dtype."""
    scope, op, shape = entry["scope"], entry["op"], entry["shape"]
    rows = tokens * top_k
    if op == "CheckpointFunction":
        return CHECKPOINT_INPUTS[min(entry["argument"], 2)]
    if scope.startswith("model.message_input"):
        return "message read: stack, norm, weights"
    if "_message_gate" in scope:
        return "message gates"
    if _ROUTER.search(scope):
        return "router"
    if _EXPERT_BLOCK.search(scope):
        if op == "_GroupedMMFunction" and shape == [rows, hidden]:
            return "expert: sorted tokens"
        if op == "_GroupedMMFunction" and shape == [rows, width]:
            return "expert: GLU output"
        if op == "MoEWeightedUnpermute" and shape == [rows, hidden]:
            return "expert: expert output"
        if op == "MoEGluDownUnpermute" and shape == [rows, 2 * width]:
            return "expert: GLU gate and up"
        if op == "Rowwise" or ".act_fn" in scope or shape == [rows, width]:
            return "expert: GLU gate and up"
        return "expert: routing indices, weights"
    if "self_attn" in scope:
        return "attention (CPU eager)"
    if _BLOCK_READ.search(scope) or ".final_input" in scope:
        return "block residual reads"
    if "convolution" in scope:
        return "short convolutions"
    if "norm" in scope.rsplit(".", 1)[-1] or "layernorm" in scope:
        return "layer norms"
    return "other"


def build_model(dims: str):
    """The text model at ``dims`` in bf16 (the modules that pin fp32 keep it), EP layers on the grouped path, every
    parameter frozen and LoRA r16 on the attention."""
    inkling2_patches.apply_inkling2_patches()
    config = Inkling2LoopTextConfig(**DIMS[dims], **STRUCTURE)
    default_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        model = Inkling2LoopForCausalLM(config)
    finally:
        torch.set_default_dtype(default_dtype)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("message_input.query"):
                param.normal_()
            elif "_message_gate." in name and "_gate_proj." in name:
                param.normal_(std=0.2)
    ep_config = EPConfig(
        ep_size=1,
        stage_world_size=1,
        stage_base_rank=get_global_rank(),
        nvlink_domain_size=1,
        use_grouped_gemm=True,
        experts_fsdp_managed=True,
    )
    with patch.object(ep_config_module, "supports_grouped_mm", return_value=True):
        apply_ep_layers(model, ep_config)
    model.requires_grad_(False)
    return get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules=LORA_TARGETS)).train()


def run(args) -> dict:
    """One forward and backward of ``args.tokens`` tokens; the census is of the forward."""
    torch.manual_seed(0)
    with ExitStack() as stack:
        stack.enter_context(patch.object(F, "grouped_mm", reference_grouped_mm, create=True))
        if args.cuda_save_sets:
            for name in CUDA_PREDICATES:
                stack.enter_context(patch.object(inkling2_patches, name, lambda *a, **k: True))
        peft_model = build_model(args.dims)
        model = peft_model.base_model.model
        storages = {t.untyped_storage().data_ptr() for t in (*peft_model.parameters(), *peft_model.buffers())}
        census = Census(storages)
        handles = census.attach(model)
        for function_class in CUSTOM_FUNCTIONS:
            census.wrap_apply(function_class, stack)
        if args.checkpoint:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
        ids = torch.randint(0, 500, (1, args.tokens), generator=torch.Generator().manual_seed(1))
        with torch.autograd.graph.saved_tensors_hooks(census.pack, lambda tensor: tensor):
            loss = peft_model(input_ids=ids, labels=ids).loss
        loss.backward()
        for handle in handles:
            handle.remove()
    config = model.config
    per_call: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for entry in census.entries:
        entry["role"] = role_of(
            entry, args.tokens, config.hidden_size, config.moe_intermediate_size, config.num_experts_per_tok
        )
        per_call[entry["call"]][entry["role"]] += entry["bytes"]
    return {
        "dims": args.dims,
        "tokens": args.tokens,
        "checkpoint": args.checkpoint,
        "cuda_save_sets": args.cuda_save_sets,
        "switches": {key: value for key, value in sorted(os.environ.items()) if key.startswith("HALO_")},
        "calls": {str(call): dict(roles) for call, roles in sorted(per_call.items())},
        "entries": census.entries,
        "loss": loss.item(),
    }


def table(result: dict) -> str:
    """KiB per token per call for the 24 calls without messages and the 24 looped calls of passes 2 and 3, whose
    message read is charged to the call it feeds."""
    tokens, calls = result["tokens"], result["calls"]
    groups = {
        "calls without messages (24)": [c for c in range(LAYER_CALLS) if c not in LOOPED_CALLS],
        "looped calls with messages (24)": list(LOOPED_CALLS),
    }
    roles = sorted({role for roles in calls.values() for role in roles})
    lines = []
    for title, members in groups.items():
        lines += [f"\n{title}, KiB per token per call, mean", "| Role | KiB/token/call |", "| --- | ---: |"]
        total = 0.0
        for role in roles:
            value = sum(calls.get(str(c), {}).get(role, 0) for c in members) / len(members) / tokens / 1024
            total += value
            if value:
                lines.append(f"| {role} | {value:.2f} |")
        lines.append(f"| **total** | **{total:.2f}** |")
    lines.append(f"\nwhole forward, KiB per token: {sum(e['bytes'] for e in result['entries']) / tokens / 1024:.1f}")
    return "\n".join(lines)


def retally(path: str) -> dict:
    """A saved census with its roles and per call sums recomputed, so a change to :func:`role_of` needs no new run."""
    with open(path) as handle:
        result = json.load(handle)
    config = DIMS[result["dims"]]
    per_call: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for entry in result["entries"]:
        entry["role"] = role_of(
            entry,
            result["tokens"],
            config["hidden_size"],
            config["moe_intermediate_size"],
            config["num_experts_per_tok"],
        )
        per_call[entry["call"]][entry["role"]] += entry["bytes"]
    result["calls"] = {str(call): dict(roles) for call, roles in sorted(per_call.items())}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dims", choices=sorted(DIMS), default="tiny")
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--checkpoint", action="store_true", help="every layer call under a reentrant checkpoint")
    parser.add_argument(
        "--cuda-save-sets", action="store_true", help="the fused kernels' save sets, under the Triton interpreter"
    )
    parser.add_argument("--json", help="write the full census here")
    parser.add_argument("--retally", metavar="JSON", help="print the table of a saved census, roles recomputed")
    args = parser.parse_args()
    if args.retally:
        print(table(retally(args.retally)))
        return
    result = run(args)
    print(table(result))
    if args.json:
        with open(args.json, "w") as handle:
            json.dump(result, handle, indent=1)


if __name__ == "__main__":
    main()
