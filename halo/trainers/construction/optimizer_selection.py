"""Which optimizer a trainer run builds: AdamWBF16, a toolkit-named optimizer, the tensor-type-grouped build, or
stock."""

import logging

import torch

from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.optimizers.adamw_bf16 import adamw_bf16_optimizer_from_args
from halo.optimizers.param_groups import build_tensor_type_grouped_optimizer
from halo.optimizers.registry import (
    NAMED_OPTIMIZER_BUILDERS,
    STOCK_ADAMW_OPTIMIZERS,
    optim_name,
    register_custom_optimizers,
)
from halo.optimizers.remainder_master import (
    REMAINDER_MASTER_ENV,
    mark_remainder_master,
    reject_unsupported_run,
    remainder_master_enabled,
)
from halo.runtime.ranks import is_global_main_process
from halo.trainers.construction.trainer_rules import reject_conflicting_optimizer_choice

logger = logging.getLogger(__name__)

register_custom_optimizers()


def resolve_bf16_optimizer(explicit: bool | None, config, training_args, *, replicated_ddp: bool) -> bool:
    """The ctor kwarg wins, then the config; else auto-enabled under ``bf16`` on stock AdamW, so an explicit ``optim``
    stands."""
    if explicit is None:
        explicit = config.bf16_optimizer
    if explicit is not None:
        reject_conflicting_optimizer_choice(explicit, training_args)
        return explicit
    if training_args is None or not getattr(training_args, "bf16", False):
        return False
    if optim_name(training_args.optim) not in STOCK_ADAMW_OPTIMIZERS:
        return False
    if replicated_ddp:
        # Replicated DDP is outside the validated SR matrix (FSDP/EP/TP/HSDP).
        if is_global_main_process():
            logger.warning(
                "bf16=True with replicated DDP (accelerate MULTI_GPU): "
                "skipping AdamWBF16 stochastic-rounding auto-enable to avoid "
                "cross-replica weight drift. Use FSDP/EP/TP for SR, or set "
                "bf16_optimizer=True explicitly to override."
            )
        return False
    return True


def mark_ep_expert_masters(model: torch.nn.Module) -> int:
    """Mark the base expert parameters of every EP layer whose config meets ``fp32_experts`` with remainder masters, and
    return how many. Run where the optimizer is built, since the loaders may have replaced the Parameter objects the
    layers marked at construction. A trainable expert parameter that is not bf16 there raises: it would step as a bf16
    parameter with stochastic rounding, which is neither master."""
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
                    f"stores. Set {REMAINDER_MASTER_ENV}=0."
                )
            mark_remainder_master(param)
            marked += param.numel()
    return marked


def build_optimizer(
    model,
    args,
    decay_parameters,
    *,
    bf16_optimizer: bool,
    config,
    has_ep_layers: bool,
    get_optimizer_cls_and_kwargs,
):
    """The toolkit's optimizer for this run, or ``None`` where the base Trainer's stock build applies."""
    optim = optim_name(args.optim)
    # Only EP expert layers hold remainder masters, so a run without them (dense, or no EP layer) never reaches the
    # switch, which is on by default.
    if has_ep_layers and remainder_master_enabled():
        mark_ep_expert_masters(model)
        reject_unsupported_run(model, args, bf16_optimizer=bf16_optimizer)
    if bf16_optimizer:
        return adamw_bf16_optimizer_from_args(model, args, decay_parameters)
    if optim in NAMED_OPTIMIZER_BUILDERS:
        return NAMED_OPTIMIZER_BUILDERS[optim][0](model, args, decay_parameters)
    # Stock SGD's foreach cannot mix FSDP2 DTensors with plain EP tensors; kept narrow to spare other optims.
    if config.fp32_non_ep_params or (optim == "sgd" and has_ep_layers):
        return build_tensor_type_grouped_optimizer(model, args, decay_parameters, get_optimizer_cls_and_kwargs)
    return None
