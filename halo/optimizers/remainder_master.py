"""An fp32 master weight stored as its bf16 compute value plus an int16 remainder (``HALO_BF16_REMAINDER_MASTER``).

The parameter is the bf16 value the compute reads, with no per use cast. The optimizer owns the low bits as an int16
state tensor and rebuilds the fp32 master only inside its step. Same 4 bytes an element as an fp32 master, with
bf16 weight gradients in place of fp32 ones.

The split is the one Transformer Engine's ``FusedAdam(store_param_remainders=True)`` makes, with one change: the bf16
half is the round to nearest even of the fp32 value, exactly what ``fp32.to(torch.bfloat16)`` gives, so the forward
reads the same weights the fp32 master gave. ``remainder = bits(fp32) - (bits(bf16) << 16)`` then lies in
``[-32768, 32768]``, and 32768 is one value too many for an int16. It occurs only where the low half of the fp32
bits is exactly 0x8000 and the bf16 value is even (a tie that round to nearest even rounds down), which is one
fp32 value in 2**17. There the remainder is clamped to 32767, so the stored master is one fp32 ulp (2**-24 relative)
below the value the update computed and the bf16 half still equals the round to nearest of what is stored. No
split of 2**32 fp32 values into a bf16 half equal to round to nearest and an int16 can avoid it: an even bf16 value is
the round to nearest of 65,537 fp32 values and an int16 holds 65,536.
"""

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
    """Off unless ``HALO_BF16_REMAINDER_MASTER`` is set: expert masters stay fp32 parameters."""
    return env_flag(REMAINDER_MASTER_ENV, default=False)


def split_fp32(value: Tensor) -> tuple[Tensor, Tensor]:
    """``(high, remainder)``: ``high`` is ``value.to(bfloat16)`` (round to nearest even), ``remainder`` the int16 that
    :func:`join_fp32` adds to ``high``'s bits to rebuild ``value``. The one tie that overflows the int16 clamps."""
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


def mark_ep_expert_masters(model: torch.nn.Module) -> int:
    """Mark the base expert parameters of every EP layer whose config meets ``fp32_experts`` with remainder masters, and
    return how many. Run where the optimizer is built, since the loaders may have replaced the Parameter objects the
    layers marked at construction. A trainable expert parameter that is not bf16 there raises: it would step as a bf16
    parameter with stochastic rounding, which is neither master."""
    from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers

    marked = 0
    for path, layer in named_ep_layers(model):
        if not layer.ep_config.remainder_master_experts:
            continue
        for name, param in layer._base_expert_named_params():
            if not param.requires_grad:
                continue
            if param.dtype != torch.bfloat16:
                raise RuntimeError(
                    f"{REMAINDER_MASTER_ENV}=1: {path}.{name} is {param.dtype}, not the bf16 a remainder master "
                    f"stores. Unset {REMAINDER_MASTER_ENV}."
                )
            mark_remainder_master(param)
            marked += param.numel()
    return marked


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
            f"the whole master. Unset {REMAINDER_MASTER_ENV}."
        )
    accumulation = getattr(args, "gradient_accumulation_steps", 1) or 1
    if accumulation != 1:
        raise RuntimeError(
            f"{REMAINDER_MASTER_ENV}=1 with gradient_accumulation_steps={accumulation}: the expert gradients would "
            f"accumulate in bf16 where an fp32 master sums them in fp32. Unset {REMAINDER_MASTER_ENV} or use 1."
        )
