"""Liger-backed cross-entropy scoped to ``transformers.loss.loss_utils``, the fused-loss forward every
toolkit causal-LM spec installs, and the fused head loss a caller scoring hidden states itself runs."""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F
from liger_kernel.backends.dispatch import resolve_impl
from liger_kernel.transformers import LigerCrossEntropyLoss
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy
from transformers.loss import loss_utils

from halo.kernels.bf16_cross_entropy import bf16_cross_entropy_sum
from halo.kernels.logprobs import LABEL_IGNORE_INDEX, chunked_token_sum, cross_entropy_sum, logit_chunk_rows
from halo.model_loading.liger.sync_free_cross_entropy import sync_free_cross_entropy_sum, uses_sync_free_cross_entropy
from halo.models.head_transform import HeadTransform, resolve_head_transform, resolve_head_transform_spec
from halo.models.introspection.config_access import get_config_field
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.upstream.upstream_guard import resolve_cache_name, takes_legacy_cache_names

if (
    TYPE_CHECKING
):  # Liger's fused-model package loads every family's modeling module: only annotations and lint read it.
    from liger_kernel.transformers.model.loss_utils import LigerForCausalLMLoss
    from liger_kernel.transformers.model.output_classes import LigerMoeCausalLMOutputWithPast

# Captured before any patch so the CPU / unsupported-kwarg fallback below cannot recurse.
_TORCH_CROSS_ENTROPY = F.cross_entropy
# The Liger implementation of cross-entropy whose kernels the sync-free sum replays.
_LIGER_TRITON_IMPL = "nvidia-triton"

# The tensor attribute that carries the argmax-hit count out of the loss, readable through :func:`token_accuracy_count`.
TOKEN_ACCURACY_COUNT_ATTR = "token_accuracy_count"


@functools.lru_cache(maxsize=1)
def _default_ce():
    return LigerCrossEntropyLoss(ignore_index=LABEL_IGNORE_INDEX, reduction="mean")


def liger_cross_entropy(
    input: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor | None = None,
    size_average: bool | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    reduce: bool | None = None,
    reduction: str = "mean",
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Drop-in ``F.cross_entropy`` backed by Liger; CPU tensors and deprecated ``size_average``/``reduce`` stay on
    torch, as Liger is Triton/CUDA-only. A plain sum takes the sync-free kernels while a captured step graph runs."""
    if not input.is_cuda or size_average is not None or reduce is not None:
        return _TORCH_CROSS_ENTROPY(
            input,
            target,
            weight=weight,
            size_average=size_average,
            ignore_index=ignore_index,
            reduce=reduce,
            reduction=reduction,
            label_smoothing=label_smoothing,
        )
    if (
        uses_sync_free_cross_entropy()
        and weight is None
        and (ignore_index, reduction, label_smoothing) == (LABEL_IGNORE_INDEX, "sum", 0.0)
        and resolve_impl("cross_entropy", device=input.device).impl_name == _LIGER_TRITON_IMPL
    ):
        return sync_free_cross_entropy_sum(input, target)
    if weight is not None or (ignore_index, reduction, label_smoothing) != (LABEL_IGNORE_INDEX, "mean", 0.0):
        return LigerCrossEntropyLoss(
            weight=weight,
            ignore_index=ignore_index,
            reduction=reduction,
            label_smoothing=label_smoothing,
        )(input, target)
    return _default_ce()(input, target)


class _AttributeOverride:
    """Read-through view of a module with attributes replaced; writes reach the wrapped module, so a later writer
    through ``torch.nn`` (upstream Liger's appliers) mutates the real one."""

    def __init__(self, wrapped, **overrides):
        object.__setattr__(self, "_wrapped", wrapped)
        object.__setattr__(self, "_overrides", overrides)

    def __getattr__(self, name: str):
        overrides = self.__dict__["_overrides"]
        return overrides[name] if name in overrides else getattr(self.__dict__["_wrapped"], name)

    def __setattr__(self, name: str, value) -> None:
        setattr(self.__dict__["_wrapped"], name, value)


# ``loss_utils`` reaches cross-entropy only as ``nn.functional.cross_entropy``, so overriding its ``nn`` global
# redirects that call alone. Assigning ``torch.nn.functional.cross_entropy`` would swap the kernel process-wide,
# including CP's fp32 loss and any 3-D or soft-target call, which this replacement cannot serve.
_LOSS_UTILS_NN = _AttributeOverride(
    nn, functional=_AttributeOverride(nn.functional, cross_entropy=liger_cross_entropy)
)


def patch_loss_utils_cross_entropy() -> None:
    """Route ``transformers.loss.loss_utils``' cross-entropy through Liger, and score ``ForCausalLM`` losses over the
    head's own bf16 plane. Idempotent."""
    loss_utils.nn = _LOSS_UTILS_NN
    patch_loss_utils_bf16_loss()


_STOCK_FOR_CAUSAL_LM_LOSS = loss_utils.ForCausalLMLoss

# Whether the caller above the folded bf16 loss proved it hands the op exactly ``1.0``. False until a trainer that
# checked its own step says so (:func:`declare_folded_bf16_loss_unit_upstream_scale`), so a step whose scaling is
# unknown still gets its scalar applied.
_UPSTREAM_SCALE_IS_UNIT = False


def declare_folded_bf16_loss_unit_upstream_scale() -> None:
    """Tell the folded bf16 loss that the step above it hands it exactly ``1.0``, so its backward stores the plane it
    wrote instead of multiplying it by the caller's scalar.

    The SFT trainer calls this once it has proved its step's scaling (``_settle_folded_bf16_loss``), and
    :func:`unpatch_loss_utils_bf16_loss` takes it back. The declaration is process-wide, as the patch is: one trainer
    whose step is proved holds for the process.
    """
    global _UPSTREAM_SCALE_IS_UNIT
    _UPSTREAM_SCALE_IS_UNIT = True


def _reset_folded_bf16_loss_declarations() -> None:
    global _UPSTREAM_SCALE_IS_UNIT
    _UPSTREAM_SCALE_IS_UNIT = False


# Every mapping entry the stock causal-LM loss serves, so the replacement covers a family declared as
# ``ForConditionalGeneration`` as well as one declared as ``ForCausalLM``.
_CAUSAL_LM_LOSS_KEYS = tuple(key for key, loss in loss_utils.LOSS_MAPPING.items() if loss is _STOCK_FOR_CAUSAL_LM_LOSS)


def bf16_for_causal_lm_loss(
    logits: torch.Tensor,
    labels: torch.Tensor | None,
    vocab_size: int,
    num_items_in_batch: torch.Tensor | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    shift_labels: torch.Tensor | None = None,
    **kwargs,
) -> torch.Tensor:
    """``ForCausalLMLoss`` without the fp32 logits plane: the head's bf16 logits go to the cross-entropy as they are,
    and the batch's count is folded into the gradient it writes.

    The stock loss upcasts the plane (a second copy of the same values), streams the fp32 copy, scales it and casts it
    back; :func:`halo.kernels.bf16_cross_entropy.bf16_cross_entropy_sum` computes the same values from the bf16 plane
    in one rounding. Every call outside that path keeps the stock loss: logits that are not bf16, no
    ``num_items_in_batch`` (the mean reduction needs the count on the host, which is the read this path removes), a
    count that is not a tensor already on the logits' device (building or copying one mid step is the synchronisation
    this path removes, and stock takes it instead), an ``ignore_index`` other than the kit's, or a keyword the stock
    path would hand to ``torch``'s cross-entropy.
    """
    if (
        logits.dtype == torch.bfloat16
        and torch.is_tensor(num_items_in_batch)
        and num_items_in_batch.device == logits.device
        and ignore_index == LABEL_IGNORE_INDEX
        and logits.stride(-1) == 1
        and not {"weight", "label_smoothing", "size_average", "reduce", "softcap"} & kwargs.keys()
    ):
        if shift_labels is None:
            if labels is None:
                raise ValueError("bf16_for_causal_lm_loss requires labels or shift_labels")
            labels = F.pad(labels, (0, 1), value=ignore_index)
            shift_labels = labels[..., 1:].contiguous()
        targets = shift_labels.reshape(-1).to(logits.device).contiguous()
        # ``keep_logits=False``: this path's metrics take the accuracy count off the loss itself and no longer read
        # ``outputs.logits``, so the gradient reuses the logits' plane and no second plane of ``rows * vocab`` exists.
        loss, token_accuracy_count = bf16_cross_entropy_sum(
            logits.reshape(-1, vocab_size),
            targets,
            num_items_in_batch,
            keep_logits=False,
            unit_upstream_scale=_UPSTREAM_SCALE_IS_UNIT,
            return_token_accuracy=True,
        )
        # The count rides the tensor, because ``ForCausalLM.forward`` builds ``CausalLMOutputWithPast(loss=loss, ...)``
        # itself: a loss function cannot add a field to that object, and the trainer holds the loss. It counts the rows
        # whose prediction is their target, so the metric's window weighs it by the batch's own token count.
        setattr(loss, TOKEN_ACCURACY_COUNT_ATTR, token_accuracy_count)
        return loss
    return _STOCK_FOR_CAUSAL_LM_LOSS(
        logits=logits,
        labels=labels,
        vocab_size=vocab_size,
        num_items_in_batch=num_items_in_batch,
        ignore_index=ignore_index,
        shift_labels=shift_labels,
        **kwargs,
    )


def takes_shift_labels(loss) -> bool:
    """Whether ``loss`` scores shift labels handed to it rather than shifting ``labels`` itself, which a forward that
    projects selected positions needs: the stock causal-LM loss does, and so does
    :func:`bf16_for_causal_lm_loss`, which falls back to the stock one wherever it cannot run."""
    return loss in (_STOCK_FOR_CAUSAL_LM_LOSS, bf16_for_causal_lm_loss)


def token_accuracy_count(loss: torch.Tensor | None) -> torch.Tensor | None:
    """The number of rows whose argmax is their target, when ``loss`` came from :func:`bf16_for_causal_lm_loss`, and
    ``None`` for any other loss: the count rides the loss tensor because ``ForCausalLM.forward`` builds its own output
    object, so a loss function has nowhere else to put it. A caller that finds ``None`` reads accuracy off the logits
    plane as before, which is what a step scored by the stock loss or a fused head does.
    """
    return getattr(loss, TOKEN_ACCURACY_COUNT_ATTR, None)


def patch_loss_utils_bf16_loss() -> None:
    """Score causal-LM losses through :func:`bf16_for_causal_lm_loss`. Idempotent.

    It writes the mapping the model's ``loss_function`` property reads on every call, so a model built before the
    patch resolves the replacement, and :func:`unpatch_loss_utils_bf16_loss` takes it back for a step whose loss is
    rescaled after the head's.
    """
    for key in _CAUSAL_LM_LOSS_KEYS:
        loss_utils.LOSS_MAPPING[key] = bf16_for_causal_lm_loss


def unpatch_loss_utils_bf16_loss() -> None:
    """Restore the stock causal-LM loss, for a run whose backward would scale the loss after the head's: the folded
    gradient carries the batch's own scale, so a second one would have nowhere to land. Clears the unit-scale
    declaration too, so a later install starts from the safe default."""
    for key in _CAUSAL_LM_LOSS_KEYS:
        loss_utils.LOSS_MAPPING[key] = _STOCK_FOR_CAUSAL_LM_LOSS
    _reset_folded_bf16_loss_declarations()


def _resolve_fused_scoring(model: nn.Module, skip_logits: bool | None, has_labels: bool) -> tuple[bool, HeadTransform]:
    """Whether a forward scores through the fused loss (unset, a training forward with labels does), and the family's
    head transform; checked before the backbone runs."""
    if skip_logits and not has_labels:
        raise ValueError("skip_logits is True, but labels and shift_labels are None")
    if skip_logits is None:
        skip_logits = model.training and has_labels
    transform = resolve_head_transform_spec(type(model)).transform(model.config)
    if skip_logits and (transform.softcap is not None or transform.vocab_size is not None):
        raise ValueError(
            f"Liger fused_linear_cross_entropy cannot reproduce the head of {type(model).__name__} "
            f"({transform}): the fused loss contracts the hidden states with lm_head.weight directly, "
            f"so a softcap or a vocabulary cut would be dropped. Set fused_linear_cross_entropy: false "
            f"in liger_kernel_config."
        )
    return skip_logits, transform


def _resolve_router_logits_flag(model: nn.Module, explicit: bool | None, router_aux_loss_in_head: bool) -> bool | None:
    """The ``output_router_logits`` to forward as the family's head does: an explicit value as given, True where only
    the config asks, else ``None`` (the backbone resolves an omitted flag from the config)."""
    requested = explicit if explicit is not None else get_config_field(model.config, "output_router_logits", False)
    if requested and router_aux_loss_in_head:
        raise ValueError(
            f"Liger fused_linear_cross_entropy on {type(model).__name__} requires "
            f"output_router_logits=False: the fused loss replaces the lm_head projection the "
            f"family's own head runs before assembling a router aux loss, so nothing would add "
            f"that term to the objective. Use moe_balancing: bias_update (or none), or set "
            f"fused_linear_cross_entropy: false in liger_kernel_config."
        )
    if explicit is not None:
        return explicit
    return True if requested else None


def supervised_rows(
    hidden_states: torch.Tensor, labels: torch.Tensor | None, shift_labels: torch.Tensor | None, ignore_index: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather the supervised rows of ``hidden_states`` with shape ``[B, S, H]`` and their targets.
    Unshifted labels score the next token in the same row. Pre-shifted labels with shape ``[B, S]`` are used as given;
    with shape ``[B, S-1]``, the final position in each row is ignored. Dropped rows receive zero gradient."""
    if shift_labels is None:
        if labels is None:
            raise ValueError("supervised_rows requires labels or shift_labels")
        row_targets = F.pad(labels, (0, 1), value=ignore_index)[..., 1:]
    else:
        batch, sequence, _ = hidden_states.shape
        if shift_labels.shape == (batch, sequence - 1):
            row_targets = F.pad(shift_labels, (0, 1), value=ignore_index)
        elif shift_labels.shape == (batch, sequence):
            row_targets = shift_labels
        else:
            raise ValueError(
                f"supervised_rows expects shift_labels with shape {(batch, sequence)} or {(batch, sequence - 1)}, "
                f"got {tuple(shift_labels.shape)}"
            )
    row_targets = row_targets.reshape(-1)
    rows = hidden_states.reshape(-1, hidden_states.shape[-1])
    keep = row_targets != ignore_index
    return rows[keep], row_targets[keep]


def _liger_fused_loss():
    """Liger's fused causal-LM loss, resolved by the first fused step: importing it loads Liger's fused-model package,
    and every family's modeling module with it. A name of its own here so a test replaces the contraction, which is
    how a CPU run takes it; the forward below calls whatever this module binds."""
    if "LigerForCausalLMLoss" in globals():
        return LigerForCausalLMLoss
    from liger_kernel.transformers.model.loss_utils import LigerForCausalLMLoss as loss  # noqa: PLC0415

    return loss


def __getattr__(name: str):
    """The fused loss under the name this module held before the import moved, so a test that patches it — a torch copy
    of the contraction on a CPU run — is what the forward below calls."""
    if name == "LigerForCausalLMLoss":
        return _liger_fused_loss()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _fused_causal_lm_loss(
    model: nn.Module,
    transform,
    hidden_states: torch.Tensor,
    labels,
    shift_labels,
    kwargs: dict,
    supervised_head: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The fused loss and token accuracy over the kept hidden states, the logit scale folded onto them.
    ``supervised_head`` hands the kernel only the rows with a trained target, as ``shift_labels``; the loss is the
    same sum over the same positions, and an empty selection keeps every row, as the kernel chunks by row count."""
    if getattr(model.lm_head, "bias", None) is not None:
        raise ValueError(
            f"Liger fused_linear_cross_entropy computes logits from lm_head.weight alone, but "
            f"{type(model).__name__} carries an lm_head bias — the fused loss would silently "
            f"differ from the unfused one. Set fused_linear_cross_entropy: false for this "
            f"checkpoint."
        )
    # LigerForCausalLMLoss applies the shift, the `num_items_in_batch` normalisation matching ForCausalLMLoss (a mean
    # would normalise per-rank, scaling the loss by world_size), and the token accuracy TRL reads under
    # use_liger_kernel.
    from liger_kernel.transformers.model.loss_utils import (  # noqa: PLC0415 — loads the family modeling modules
        unpack_cross_entropy_result,
    )

    fused_loss = _liger_fused_loss()
    fused_hidden_states = transform.scale_hidden(hidden_states)
    if transform.logit_scale is not None:
        fused_hidden_states = fused_hidden_states * transform.logit_scale
    if supervised_head:
        rows, targets = supervised_rows(fused_hidden_states, labels, shift_labels, LABEL_IGNORE_INDEX)
        if (
            targets.numel()
            and targets.numel() < fused_hidden_states.reshape(-1, fused_hidden_states.shape[-1]).shape[0]
        ):
            fused_hidden_states, labels, shift_labels = rows, None, targets
    result = fused_loss(
        hidden_states=fused_hidden_states,
        lm_head_weight=model.lm_head.weight,
        labels=labels,
        shift_labels=shift_labels,
        # Off the head, as a composite wrapper's `config.hidden_size` is the wrapper's.
        hidden_size=model.lm_head.weight.shape[-1],
        **kwargs,
    )
    loss, _, token_accuracy, _ = unpack_cross_entropy_result(result)
    return loss, token_accuracy


def build_lce_forward(router_aux_loss_in_head: bool = False, fp32_logits: bool = False) -> Callable:
    """A fused-loss ``forward`` applying the family's head transform. A logit scale folds onto the hidden states
    (``(s·h) @ Wᵀ == s·(h @ Wᵀ)``), bit-exact in bf16 for power-of-two scales; a softcap or vocabulary cut is refused.
    ``router_aux_loss_in_head`` refuses ``output_router_logits``, since nothing would add that term to the
    objective. ``fp32_logits`` casts the logits of a forward that returns them, as the family's own head does. The
    backbone takes and returns the cache under the name its forward declares, since remote code keeps the legacy one."""

    @takes_legacy_cache_names
    def lce_forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        skip_logits: bool | None = None,
        supervised_head: bool = False,
        **kwargs,
    ) -> LigerMoeCausalLMOutputWithPast:
        shift_labels = kwargs.pop("shift_labels", None)
        # From kwargs: `honors_router_logits_flag` looks for this parameter on the forward, and declaring it would
        # report that a family whose head lacks it honors the flag, moving its router balancing off `bias_update`.
        explicit_router_logits = kwargs.pop("output_router_logits", None)
        skip_logits, transform = _resolve_fused_scoring(
            self, skip_logits, labels is not None or shift_labels is not None
        )
        router_logits_flag = _resolve_router_logits_flag(self, explicit_router_logits, router_aux_loss_in_head)
        if router_logits_flag is not None:
            kwargs["output_router_logits"] = router_logits_flag

        cache_name = resolve_cache_name(self.model.forward)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **{cache_name: cache},
            **kwargs,
        )

        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        kept_hidden_states = outputs.last_hidden_state[:, slice_indices, :]
        logits = loss = token_accuracy = None
        if skip_logits:
            loss, token_accuracy = _fused_causal_lm_loss(
                self, transform, kept_hidden_states, labels, shift_labels, kwargs, supervised_head
            )
        else:
            logits = transform.project(self.lm_head, kept_hidden_states)
            if fp32_logits:
                logits = logits.float()
            if labels is not None or shift_labels is not None:
                loss = self.loss_function(
                    logits=logits, labels=labels, shift_labels=shift_labels, vocab_size=logits.shape[-1], **kwargs
                )

        # Liger's own output class: TRL reads token_accuracy off it whenever use_liger_kernel is on.
        from liger_kernel.transformers.model.output_classes import (  # noqa: PLC0415 — loads the family modules
            LigerMoeCausalLMOutputWithPast,
        )

        return LigerMoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=None,
            token_accuracy=token_accuracy,
            logits=logits,
            cache=getattr(outputs, cache_name),
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=getattr(outputs, "router_logits", None),
        )

    return lce_forward


class FusedHeadLossUnavailable(ValueError):
    """Liger's fused linear cross-entropy cannot reproduce a model's head path; the message says why."""


def fused_head_ce_sum(
    head: nn.Linear,
    transform: HeadTransform,
    hidden: torch.Tensor,
    targets: torch.Tensor,
    *,
    frozen_head: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The fp32 cross-entropy summed over the rows of ``hidden`` under ``transform.project(head, hidden)``, and each
    supervised row's argmax (``-1`` when ignored), through Liger's fused linear cross-entropy: a loop over row chunks,
    each a head GEMM and a Triton cross-entropy kernel that writes the gradients in the forward, so no ``[N, V]`` logits
    plane exists. A logit scale needs a bias-free head; the softcap runs in the cross-entropy kernel. ``frozen_head``
    leaves the head out of the graph, as Liger keys the weight gradient on the weight's ``requires_grad``."""
    weight, bias = transform.kept_rows(head.weight, head.bias)
    if frozen_head:
        weight, bias = weight.detach(), None if bias is None else bias.detach()
    fused_hidden = transform.scale_hidden(hidden)
    if transform.logit_scale is not None:
        fused_hidden = fused_hidden * transform.logit_scale
    result = liger_fused_linear_cross_entropy(
        fused_hidden,
        weight,
        targets,
        bias,
        ignore_index=LABEL_IGNORE_INDEX,
        reduction="sum",
        softcap=transform.softcap,
        accum_dtype=torch.float32,
        return_predicted_tokens=True,
    )
    return result.loss, result.predicted_tokens


def fused_head_loss(model: nn.Module) -> Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """:func:`fused_head_ce_sum` bound to ``model``'s head. Raises :class:`FusedHeadLossUnavailable` on a PEFT tuner or
    a low-precision module on the output embedding, an unverifiable head path, or a logit scale over a biased head."""
    base = base_transformers_model(model)
    head = base.get_output_embeddings()
    if not isinstance(head, nn.Linear) or type(head).forward is not nn.Linear.forward:
        raise FusedHeadLossUnavailable(
            f"{type(base).__name__}'s output embedding is a {type(head).__name__}, not a plain nn.Linear"
        )
    if any(getattr(module, "base_layer", None) is head for module in base.modules()):
        raise FusedHeadLossUnavailable(
            f"a PEFT tuner wraps {type(base).__name__}'s output embedding, whose delta the kernel would drop"
        )
    try:
        transform = resolve_head_transform(base)
    except (TypeError, ValueError) as error:
        raise FusedHeadLossUnavailable(str(error)) from error
    if transform.logit_scale is not None and head.bias is not None:
        raise FusedHeadLossUnavailable(
            f"{type(base).__name__}'s logit scale multiplies a biased head, so it cannot fold onto the hidden states"
        )
    return functools.partial(fused_head_ce_sum, head, transform)


def head_token_ce_sum(model: nn.Module, *, fused: bool) -> Callable[..., torch.Tensor]:
    """``(hidden [N, H], targets [N], *, frozen_head) -> fp32 CE sum`` under ``model``'s head path, for hidden states
    the forward's own loss does not score: Liger's fused linear cross-entropy where ``fused`` and the rows sit on a GPU,
    else chunked fp32 logits, the fallback CP and PP use. An empty plane skips Liger, whose chunking divides by its
    length."""
    base = base_transformers_model(model)
    head = base.get_output_embeddings()
    transform = resolve_head_transform(base)
    chunk_rows = logit_chunk_rows(head.out_features)
    fused_loss = fused_head_loss(base) if fused else None

    def chunk_ce(frozen_head: bool, hidden: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        project = head
        if frozen_head:
            weight, bias = head.weight.detach(), None if head.bias is None else head.bias.detach()
            project = functools.partial(F.linear, weight=weight, bias=bias)
        return cross_entropy_sum(transform.project(project, hidden), targets)

    def score(hidden: torch.Tensor, targets: torch.Tensor, *, frozen_head: bool = False) -> torch.Tensor:
        if fused_loss is not None and hidden.is_cuda and targets.numel() > 0:
            return fused_loss(hidden, targets, frozen_head=frozen_head)[0]
        return chunked_token_sum(functools.partial(chunk_ce, frozen_head), hidden, targets, chunk_rows)

    return score
