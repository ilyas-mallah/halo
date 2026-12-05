"""The Liger roles an offline GRPO run takes by default where its YAML leaves Liger off, for a family whose
:class:`~halo.model_loading.liger.family_specs.LigerFamilySpec` names them (``offline_grpo_default``)."""

from __future__ import annotations

import logging

from halo.env import env_flag
from halo.hardware import is_hopper_gpu
from halo.model_loading.liger.dispatch import find_toolkit_liger_spec
from halo.model_loading.parallel.model_source import fetch_checkpoint_config
from halo.runtime.ranks import is_global_main_process
from halo.trainers.grpo.offline.unpadded_rows import may_take_unpadded_step

logger = logging.getLogger(__name__)

# "0" runs every role eager, for an A/B against the default.
LIGER_DEFAULT_ENV = "HALO_OFFLINE_GRPO_LIGER"
# One switch per role flag, so a parity pair can bisect which kernel moved a number.
ROLE_ENVS = {
    "rms_norm": "HALO_OFFLINE_GRPO_LIGER_NORMS",
    "swiglu": "HALO_OFFLINE_GRPO_LIGER_SWIGLU",
    "rope": "HALO_OFFLINE_GRPO_LIGER_ROPE",
}


def _warn(message: str) -> None:
    if is_global_main_process():
        logger.warning(message)


def apply_offline_grpo_liger_default(training_config, model_config, parallelism_config) -> None:
    """COLLECTIVE (reads the checkpoint config main-rank-first). On Hopper, for a run the unpadded step may take whose
    YAML leaves ``use_liger_kernel`` off, turns Liger on in ``training_config`` for the roles the family's spec names,
    minus those their ``HALO_OFFLINE_GRPO_LIGER*`` switches turn off. The loss stays eager and an explicit
    ``liger_kernel_config`` key wins."""
    if training_config.use_liger_kernel or not may_take_unpadded_step(training_config, parallelism_config):
        return
    spec = find_toolkit_liger_spec(fetch_checkpoint_config(model_config, tag="offline_grpo_liger_default"))
    if spec is None or not spec.offline_grpo_default:
        return
    family = spec.model_types[0]
    if not is_hopper_gpu():
        _warn(f"Liger roles NOT applied to {family}: they are enabled on Hopper only, so this run trains eager.")
        return
    roles = tuple(flag for flag in spec.offline_grpo_default if env_flag(ROLE_ENVS[flag], True))
    if not env_flag(LIGER_DEFAULT_ENV, True) or not roles:
        _warn(f"Liger roles NOT applied to {family}: {LIGER_DEFAULT_ENV} or the role switches turned every one off.")
        return
    training_config.use_liger_kernel = True
    training_config.liger_kernel_config = {
        "cross_entropy": False,
        **dict.fromkeys(ROLE_ENVS, False),
        **dict.fromkeys(roles, True),
        **(training_config.liger_kernel_config or {}),
    }
    _warn(
        f"Liger roles ON by default for {family} offline GRPO: {', '.join(roles)}. Their kernels are not bit equal to "
        f"the eager modules (a reduction order, a rounding point). {LIGER_DEFAULT_ENV}=0 runs all eager; "
        f"{', '.join(ROLE_ENVS[flag] for flag in roles)} =0 switch one role off."
    )
