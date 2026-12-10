"""Pick the expert layout of a GPT-OSS 20B run from the tokens a rank trains and the card's memory: the config's EP
layout, or ep1 with the experts FSDP-sharded (``fsdp_shard_ep1_experts``) under ZeRO-2 or ZeRO-3. Off unless
``HALO_EP_LAYOUT`` names a layout; the choice reads shapes and memory only, never a row name."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from halo.distributed.expert_parallel.placement import _RESERVE_SHARE_PERCENT
from halo.env import env_str

logger = logging.getLogger(__name__)

ENV_LAYOUT = "HALO_EP_LAYOUT"
# "" and "ep8" keep the config's layout. "auto" takes ep1 where it fits and is worth its weight traffic, "ep1" and
# "ep1z3" force that layout (ZeRO-2 or ZeRO-3) and refuse a run the memory model has no profile for.
LAYOUTS = ("ep8", "auto", "ep1", "ep1z3")
_GIB = 1024**3

# Peak allocated of gpt-oss-20b under ep1 (experts FSDP-sharded, ZeRO-2, no checkpointing, fused head) as a line in the
# tokens a rank trains. The anchor is 116.3 GiB at 16,384 tokens a rank (throughput-benchmarks.md, 8x B300, batch 1
# at 16k and batch 4 at 4k read the same), the intercept is the 61.83 GiB the same page reads at 4,096 tokens with
# checkpointing on, which holds the gathered bf16 parameters (38.9 GiB), their sharded optimizer state and almost no
# activation, so it is an upper bound on the true intercept and the line over-reads below the anchor.
_EP1_FIXED_GIB = 61.83
_EP1_ANCHOR_TOKENS = 16384
_EP1_ANCHOR_GIB = 116.3
_EP1_GIB_PER_1K_TOKENS = (_EP1_ANCHOR_GIB - _EP1_FIXED_GIB) / (_EP1_ANCHOR_TOKENS / 1024)
# What the scoped cross entropy adds over the fused head: 131.3 against 116.3 GiB at 16,384 tokens on the same card.
_EP1_UNFUSED_EXTRA_GIB_PER_1K_TOKENS = (131.3 - _EP1_ANCHOR_GIB) / (_EP1_ANCHOR_TOKENS / 1024)
# ZeRO-3 regathers a layer in the backward and keeps no more than the running group and its prefetch, so it drops the
# gathered parameters of the other layers: 38.9 GiB of bf16 parameters less about 5.6 GiB held, taken at 28 GiB.
_ZERO3_SAVED_GIB = 28.0
# ep1 refuses within this much of the placement gate's limit (95 percent of the card), so a point the stock layout
# fits and the model reads as near the edge keeps the stock layout. ZeRO-3 has no measured anchor: twice the margin.
_EDGE_MARGIN_GIB = {"ep1": 8.0, "ep1z3": 16.0}
# Below this many tokens a rank the layer's weight traffic (36.6 GB gathered, 36.6 GB reduced a step) outlasts the
# compute that hides it, so the stock layout stays.
_MIN_TOKENS_PER_RANK = 4096

# The model and layout the line was read on.
_PROFILE_NAMES = ("gpt-oss-20b", "gpt-oss-20b-bf16")
_PROFILE_WORLD = 8


@dataclass(frozen=True)
class LayoutDecision:
    """``layout`` is ``"config"`` (nothing changes), ``"ep1"`` or ``"ep1z3"``; ``predicted`` and ``limit`` are bytes of
    device pressure (0 where the memory model was not consulted)."""

    layout: str
    reason: str
    tokens: int = 0
    predicted: int = 0
    limit: int = 0

    @property
    def changed(self) -> bool:
        return self.layout != "config"

    @property
    def zero3(self) -> bool:
        return self.layout == "ep1z3"


def requested_layout() -> str:
    """The ``HALO_EP_LAYOUT`` value, ``"ep8"`` when unset; anything outside :data:`LAYOUTS` raises."""
    value = env_str(ENV_LAYOUT, "").strip().lower() or "ep8"
    if value not in LAYOUTS:
        raise ValueError(f"{ENV_LAYOUT}={value!r}: expected one of {LAYOUTS}.")
    return value


def ep1_reserved_bytes(tokens: int, total: int, *, fused_head: bool = True, zero3: bool = False) -> int:
    """The reserved pressure an ep1 run holding ``tokens`` per rank is held to on a card of ``total`` bytes: the line
    above for the allocated peak, plus the allocator's share of the card (the placement gate's 16 percent)."""
    per_1k = _EP1_GIB_PER_1K_TOKENS + (0.0 if fused_head else _EP1_UNFUSED_EXTRA_GIB_PER_1K_TOKENS)
    allocated = _EP1_FIXED_GIB + per_1k * tokens / 1024 - (_ZERO3_SAVED_GIB if zero3 else 0.0)
    return int(allocated * _GIB) + total * _RESERVE_SHARE_PERCENT // 100


def _inapplicable(profile: dict) -> str | None:
    """Why the memory model has no profile for this run, or ``None`` where it does: the model it was read on, on one
    8 rank data parallel node, a full fine tune without checkpointing, with every setting the ep1 path would change
    left at its default."""
    name = str(profile.get("model") or "").rsplit("/", 1)[-1].lower()
    checks = {
        f"model {profile.get('model')!r} is not gpt-oss-20b": name in _PROFILE_NAMES,
        f"world size {profile.get('world_size')} is not {_PROFILE_WORLD}": profile.get("world_size") == _PROFILE_WORLD,
        f"expert_parallel_size {profile.get('ep_size')} is not the whole node": profile.get("ep_size")
        == _PROFILE_WORLD,
        "context, tensor, pipeline or expert tensor parallelism is on": not profile.get("other_axes"),
        "a peft adapter run": not profile.get("use_peft"),
        "gradient checkpointing is on or planned": not profile.get("checkpointing"),
        "rows per example is not 1": profile.get("rows_per_example") == 1,
        "fp32 router, fp32 experts or fp32 non-expert masters": not profile.get("fp32"),
        "frozen quantized experts or expert LoRA": not profile.get("frozen_or_lora"),
        "fsdp_shard_ep1_experts is off": profile.get("shard_ep1_experts", True),
        "fsdp_reshard_after_forward or fsdp_defer_grad_sync is set": not profile.get("fsdp_flags"),
        "use_grouped_gemm or ep_lazy_loading is off": profile.get("grouped_and_lazy", True),
        "low precision matmuls": not profile.get("lowp"),
    }
    return next((why for why, ok in checks.items() if not ok), None)


def select_layout(mode: str, profile: dict, *, tokens: int, total: int) -> LayoutDecision:
    """The layout for ``mode`` (a value of :data:`LAYOUTS`) on a card of ``total`` bytes, ``tokens`` a rank per
    step. ``ep8`` keeps the config. ``auto`` returns the first of ep1 (ZeRO-2) and ep1 (ZeRO-3) the memory model fits
    with :data:`_EDGE_MARGIN_GIB` to spare, else the config. A forced layout needs a profile and a known token count
    but skips the fit and the token floor, and says what the model predicts."""
    if mode == "ep8":
        return LayoutDecision("config", f"{ENV_LAYOUT} is off")
    why_not = _inapplicable(profile)
    if why_not is not None:
        if mode == "auto":
            return LayoutDecision("config", f"no ep1 profile: {why_not}", tokens)
        raise ValueError(f"{ENV_LAYOUT}={mode} cannot apply here: {why_not}.")
    if tokens <= 0 or total <= 0:
        if mode == "auto":
            return LayoutDecision("config", f"tokens a rank ({tokens}) or card memory ({total}) unknown", tokens)
        raise ValueError(f"{ENV_LAYOUT}={mode} needs max_length and a CUDA device; got tokens={tokens}, card={total}.")
    fused = bool(profile.get("fused_head", True))
    limit = total * 95 // 100
    if mode in ("ep1", "ep1z3"):
        layout = mode
        predicted = ep1_reserved_bytes(tokens, total, fused_head=fused, zero3=layout == "ep1z3")
        return LayoutDecision(layout, f"forced by {ENV_LAYOUT}={mode}", tokens, predicted, limit)
    if tokens < _MIN_TOKENS_PER_RANK:
        return LayoutDecision("config", f"{tokens} tokens a rank is under {_MIN_TOKENS_PER_RANK}", tokens)
    for layout in ("ep1", "ep1z3"):
        predicted = ep1_reserved_bytes(tokens, total, fused_head=fused, zero3=layout == "ep1z3")
        if predicted + int(_EDGE_MARGIN_GIB[layout] * _GIB) <= limit:
            return LayoutDecision(layout, "predicted peak fits with the edge margin", tokens, predicted, limit)
    return LayoutDecision("config", "no ep1 layout fits with the edge margin", tokens, predicted, limit)


def log_decision(decision: LayoutDecision, mode: str) -> None:
    """One line on rank 0, whatever the outcome, so a run says which layout it trained on."""

    def gib(value: int) -> str:
        return f"{value / _GIB:.1f} GiB" if value else "n/a"

    logger.info(
        "EP layout (%s=%s): %s, %s; tokens a rank %d, predicted reserved %s, limit %s",
        ENV_LAYOUT,
        mode,
        decision.layout if decision.changed else "the config's layout",
        decision.reason,
        decision.tokens,
        gib(decision.predicted),
        gib(decision.limit),
    )
