"""An fp32 master weight stored as its bf16 compute value plus an int16 remainder (``HALO_BF16_REMAINDER_MASTER``): the
parameter is the bf16 weight the GEMM reads, the optimizer owns the low bits and rebuilds fp32 inside its step."""

import logging

import torch
from torch import Tensor

from halo.env import env_flag
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

REMAINDER_MASTER_ENV = "HALO_BF16_REMAINDER_MASTER"
REMAINDER_KEY = "remainder"
_MARK = "_halo_bf16_remainder_master"
_INT16_MIN, _INT16_MAX = -(1 << 15), (1 << 15) - 1
# One step of the bf16 half in fp32 bits, a multiply since a left shift of a negative int is not defined on every backend.
_HIGH_UNIT = 1 << 16


def remainder_master_enabled() -> bool:
    """On unless ``HALO_BF16_REMAINDER_MASTER=0``, which keeps the expert masters as fp32 parameters. Where a run cannot
    step remainder masters (expert LoRA, gradient accumulation above 1, an optimizer but AdamWBF16, an expert that did
    not load as bf16) the build raises and names the switch."""
    return env_flag(REMAINDER_MASTER_ENV, default=True)


def split_fp32(value: Tensor) -> tuple[Tensor, Tensor]:
    """``(high, remainder)``: ``high`` is ``value.to(bfloat16)`` (round to nearest even), ``remainder`` the int16 that
    :func:`join_fp32` adds to ``high``'s bits to rebuild ``value``. It is Transformer Engine's ``store_param_remainders``
    split with a nearest-even bf16 half, so the forward reads what ``fp32.to(bf16)`` gave.

    The remainder lies in ``[-32768, 32768]`` and 32768 does not fit an int16. It occurs where the low half of the bits
    is exactly 0x8000 under an even bf16 value (one fp32 value in 2**17), and clamps to 32767: the stored master is one
    fp32 ulp below the computed one and its bf16 half still rounds to itself. No split into a nearest-even bf16 half and
    an int16 avoids it, since an even bf16 value is the round of 65,537 fp32 values and an int16 tells 65,536 apart."""
    high = value.to(torch.bfloat16)
    bits = value.contiguous().view(torch.int32)
    high_bits = high.contiguous().view(torch.int16).to(torch.int32) * _HIGH_UNIT
    return high, (bits - high_bits).clamp_(_INT16_MIN, _INT16_MAX).to(torch.int16)


def join_fp32(high: Tensor, remainder: Tensor) -> Tensor:
    """The fp32 ``(high << 16) + remainder`` as bits, ``remainder`` read signed."""
    bits = high.contiguous().view(torch.int16).to(torch.int32) * _HIGH_UNIT + remainder.to(torch.int32)
    return bits.view(torch.float32)


def canonical_fp32(value: Tensor) -> Tensor:
    """What an fp32 master becomes once stored: itself, or one ulp below at the lone tie of :func:`split_fp32`."""
    return join_fp32(*split_fp32(value))


def mark_remainder_master(param: Tensor) -> None:
    """Tag a bf16 expert parameter whose fp32 master the optimizer keeps as an int16 remainder."""
    if param.dtype != torch.bfloat16:
        raise TypeError(f"a remainder master is a bf16 parameter, got {param.dtype}")
    setattr(param, _MARK, True)


def is_remainder_master(param: Tensor) -> bool:
    return bool(getattr(param, _MARK, False))


def new_remainder_state(param: Tensor) -> dict[str, Tensor]:
    """The optimizer state of a remainder master: fp32 moments, and a zero remainder, which is exact where the
    parameter was loaded from a bf16 checkpoint (every fp32 master then holds a bf16 value)."""
    local = param.to_local() if hasattr(param, "to_local") else param
    return {
        "exp_avg": torch.zeros(local.shape, dtype=torch.float32, device=local.device),
        "exp_avg_sq": torch.zeros(local.shape, dtype=torch.float32, device=local.device),
        REMAINDER_KEY: torch.zeros(local.shape, dtype=torch.int16, device=local.device),
    }


def master_fp32(param: Tensor, state: dict) -> Tensor:
    """The fp32 master of a remainder master: what a checkpoint of an fp32 expert parameter would hold."""
    return join_fp32(param.detach(), state[REMAINDER_KEY])


_announced = False


def announce() -> None:
    """Said once per process on the main process, whatever the layer count: the switch changes what trains."""
    global _announced
    if _announced or not is_global_main_process():
        return
    _announced = True
    logger.warning(
        f"{REMAINDER_MASTER_ENV}=1: the fp32 expert masters are kept as bf16 weights plus an int16 optimizer "
        f"remainder, rebuilt to fp32 inside the optimizer step, with bf16 expert weight gradients and no per use "
        f"cast. The compute weights are unchanged; a model-only resume holds the bf16 half and loses the remainder."
    )


def reject_unsupported_run(model: torch.nn.Module, args, *, bf16_optimizer: bool) -> None:
    """Raise where remainder masters exist and the run cannot step them: another optimizer would treat the bf16 weights
    as the whole master, and gradient accumulation would sum the expert gradients in bf16."""
    marked = [name for name, param in model.named_parameters() if is_remainder_master(param)]
    if not marked:
        return
    if not bf16_optimizer:
        raise RuntimeError(
            f"{REMAINDER_MASTER_ENV}=1 marked {len(marked)} expert parameter(s) (first {marked[0]!r}) but this run "
            f"builds no AdamWBF16, which owns their remainders: another optimizer would step the bf16 weights as "
            f"the whole master. Set {REMAINDER_MASTER_ENV}=0."
        )
    accumulation = getattr(args, "gradient_accumulation_steps", 1) or 1
    if accumulation != 1:
        raise RuntimeError(
            f"{REMAINDER_MASTER_ENV}=1 with gradient_accumulation_steps={accumulation}: the expert gradients would "
            f"accumulate in bf16 where an fp32 master sums them in fp32. Set {REMAINDER_MASTER_ENV}=0 or use 1."
        )
