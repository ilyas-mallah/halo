"""``HALO_SKIP_PRESENCE_AGREEMENT=1`` drops the FSDP2 gradient presence agreement (one MAX all reduce and a blocking
``.tolist()`` per agreed group per backward) on a run marked text-only, where it is redundant: no rank reaches a media
parameter and every other trainable parameter of the agreed groups holds a gradient on every rank, so the MAX over ranks
is each rank's own flags and the zero fill assigns nothing. The default and an unmarked run keep it, a rank whose
presence is not the text-only one runs it, and a real two-rank FSDP2 step of a composite takes the same gradients
either way."""

import datetime
import json
import logging
import os
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy
from torch.distributed.fsdp._fully_shard._fsdp_common import FSDPMeshInfo

from halo.distributed import fsdp
from halo.distributed.fsdp import (
    SKIP_PRESENCE_AGREEMENT_ENV,
    TEXT_ONLY_RUN_ATTR,
    IdentityParamSet,
    mark_text_only_run,
)
from tests.common.composite_rows import composite_model_and_rows
from tests.common.gloo import run_gloo_ranks

PG_TIMEOUT = datetime.timedelta(seconds=120)
FAMILIES = ("qwen3_vl", "gemma4")


class _FakeGroup:
    """What ``_agree_unsharded_grad_presence`` reads of an FSDP param group, with the MAX over peers fixed by hand."""

    def __init__(self, flags: list[bool], *, accumulated: tuple[int, ...] = ()):
        self.fsdp_params = []
        self.accumulated_calls = 0
        for index, here in enumerate(flags):
            param = SimpleNamespace(
                sharded_param=nn.Parameter(torch.zeros(2)),
                unsharded_param=nn.Parameter(torch.zeros(2)),
                unsharded_accumulated_grad=torch.zeros(2) if index in accumulated else None,
                accumulate_unsharded_grad_if_needed=self._count,
                to_accumulated_grad_if_needed=lambda: None,
            )
            param.unsharded_param.grad = torch.ones(2) if here else None
            self.fsdp_params.append(param)
        self.device = torch.device("cpu")
        self.mesh_info = FSDPMeshInfo.__new__(FSDPMeshInfo)
        self._reduce_scatter_process_group = None

    def _count(self):
        self.accumulated_calls += 1

    def media_ids(self, *indices: int) -> frozenset[int]:
        return frozenset(id(self.fsdp_params[i].sharded_param) for i in indices)

    def grads(self) -> list[bool]:
        return [param.unsharded_param.grad is not None for param in self.fsdp_params]


@pytest.fixture
def reduces(monkeypatch):
    """Counts the presence all reduces and answers each with ``peers`` ORed in, the MAX over the other ranks."""
    state = SimpleNamespace(calls=0, peers=None)

    def fake_all_reduce(tensor, op=None, group=None, **kwargs):
        assert op == dist.ReduceOp.MAX and tensor.dtype == torch.uint8
        state.calls += 1
        if state.peers is not None:
            tensor.copy_(torch.maximum(tensor, torch.tensor(state.peers, dtype=torch.uint8)))

    monkeypatch.setattr(fsdp.dist, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(fsdp, "_presence_fallback_logged", False)
    return state


def test_the_default_runs_the_agreement_and_zero_fills_what_a_peer_holds(reduces):
    group = _FakeGroup([True, False, True])
    reduces.peers = [1, 1, 1]
    fsdp._agree_unsharded_grad_presence(group)
    assert reduces.calls == 1 and group.grads() == [True, True, True]


def test_a_text_only_group_skips_the_all_reduce_and_changes_nothing(reduces):
    group = _FakeGroup([True, True, False, False])  # two text parameters, two media ones
    fsdp._agree_unsharded_grad_presence(group, group.media_ids(2, 3))
    assert reduces.calls == 0 and group.grads() == [True, True, False, False]
    assert all(param.unsharded_param.grad is None for param in group.fsdp_params[2:])


def test_where_the_skip_holds_the_agreement_would_have_changed_nothing(reduces):
    """The redundancy proof by execution: on every rank of a text-only run the agreement's output is the local flags."""
    text_only = [True, True, False, False]
    reduces.peers = text_only  # every peer holds exactly the text-only flags
    group = _FakeGroup(text_only)
    fsdp._agree_unsharded_grad_presence(group)  # the full agreement
    assert reduces.calls == 1 and group.grads() == text_only


@pytest.mark.parametrize(
    "flags",
    [[True, True, True, False], [True, False, False, False]],
    ids=["a media parameter holds a gradient", "a text parameter holds none"],
)
def test_a_presence_that_is_not_the_text_only_one_runs_the_agreement_and_says_so_once(reduces, caplog, flags):
    reduces.peers = [1, 1, 0, 0]
    with caplog.at_level(logging.WARNING, logger=fsdp.logger.name):
        first, second = _FakeGroup(flags), _FakeGroup(flags)
        media_first, media_second = first.media_ids(2, 3), second.media_ids(2, 3)
        fsdp._agree_unsharded_grad_presence(first, media_first)
        fsdp._agree_unsharded_grad_presence(second, media_second)
    assert reduces.calls == 2
    assert first.grads()[:2] == [True, True] and second.grads()[:2] == [True, True]
    assert len([r for r in caplog.records if "presence agreement runs" in r.getMessage()]) == 1


def test_the_accumulated_grad_dtype_step_still_runs_on_the_skip_path(reduces):
    group = _FakeGroup([True, False], accumulated=(0,))
    fsdp._agree_unsharded_grad_presence(group, group.media_ids(1))
    assert reduces.calls == 0 and group.accumulated_calls == 2


def test_a_frozen_media_parameter_is_not_a_flag(reduces):
    group = _FakeGroup([True, False, False])
    group.fsdp_params[2].sharded_param.requires_grad_(False)
    fsdp._agree_unsharded_grad_presence(group, group.media_ids(1, 2))
    assert reduces.calls == 0


class _Composite(nn.Module):
    config = SimpleNamespace(model_type="mistral3")

    def __init__(self):
        super().__init__()
        self.language_model = nn.Linear(2, 2)
        self.vision_tower = nn.Linear(2, 2)
        self.multi_modal_projector = nn.Linear(2, 2)


def test_the_switch_needs_the_env_and_the_text_only_mark(monkeypatch, caplog):
    model = _Composite()
    monkeypatch.delenv(SKIP_PRESENCE_AGREEMENT_ENV, raising=False)
    mark_text_only_run(model)
    assert getattr(model, TEXT_ONLY_RUN_ATTR) is True
    with caplog.at_level(logging.WARNING, logger=fsdp.logger.name):
        assert fsdp._presence_skip_media(model) is None and not caplog.records
    monkeypatch.setenv(SKIP_PRESENCE_AGREEMENT_ENV, "1")
    with caplog.at_level(logging.WARNING, logger=fsdp.logger.name):
        media = fsdp._presence_skip_media(model)
    expected = {id(p) for name in ("vision_tower", "multi_modal_projector") for p in getattr(model, name).parameters()}
    assert media == expected and len(media) == 4
    assert [r.getMessage().split(":")[0] for r in caplog.records] == [f"{SKIP_PRESENCE_AGREEMENT_ENV}=1"]
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=fsdp.logger.name):
        assert fsdp._presence_skip_media(_Composite()) is None
    assert "ignored" in caplog.text and "not marked text-only" in caplog.text


def _all_grads(model) -> dict[str, torch.Tensor]:
    return {
        name: (param.grad.full_tensor() if hasattr(param.grad, "full_tensor") else param.grad).clone()
        for name, param in model.named_parameters()
        if param.grad is not None
    }


def _wrapped_step(family: str, mesh, *, on: bool, marked: bool, image_ranks: tuple[int, ...], rank: int):
    """One FSDP2 step of a whole-model composite, its MAX presence all reduces counted: ``(grads, count)``."""
    os.environ[SKIP_PRESENCE_AGREEMENT_ENV] = "1" if on else "0"
    torch.manual_seed(0)
    model, image_row, plain_row = composite_model_and_rows(family)
    if marked:
        mark_text_only_run(model)
    count = []
    original = dist.all_reduce

    def counting(tensor, op=None, group=None, **kwargs):
        if op == dist.ReduceOp.MAX and tensor.dtype == torch.uint8:
            count.append(1)
        return original(tensor, op=op, group=group, **kwargs)

    dist.all_reduce = counting
    try:
        fsdp.apply_fsdp2_per_layer(model, mesh, MixedPrecisionPolicy(), False, IdentityParamSet())
        row = image_row if rank in image_ranks else plain_row
        model(**row).loss.backward()
        fsdp.complete_fsdp2_post_backward(fsdp.fsdp2_param_groups(model))
    finally:
        dist.all_reduce = original
    return _all_grads(model), len(count)


def _worker(rank: int, out_dir: str) -> None:
    mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("dp_shard",))
    verdicts = {}
    for family in FAMILIES:
        base, base_count = _wrapped_step(family, mesh, on=False, marked=True, image_ranks=(), rank=rank)
        skipped, skip_count = _wrapped_step(family, mesh, on=True, marked=True, image_ranks=(), rank=rank)
        unmarked, unmarked_count = _wrapped_step(family, mesh, on=True, marked=False, image_ranks=(), rank=rank)
        # Both ranks hold an image although the run is marked: not the text-only presence, so the agreement runs.
        deviating, deviating_count = _wrapped_step(family, mesh, on=True, marked=True, image_ranks=(0, 1), rank=rank)
        reference, _ = _wrapped_step(family, mesh, on=False, marked=False, image_ranks=(0, 1), rank=rank)
        verdicts[family] = {
            "base_count": base_count,
            "skip_count": skip_count,
            "unmarked_count": unmarked_count,
            "deviating_count": deviating_count,
            "skip_equal": base.keys() == skipped.keys() and all(torch.equal(base[k], skipped[k]) for k in base),
            "unmarked_equal": base.keys() == unmarked.keys() and all(torch.equal(base[k], unmarked[k]) for k in base),
            "deviating_equal": reference.keys() == deviating.keys()
            and all(torch.equal(reference[k], deviating[k]) for k in reference),
            "grads": len(base),
        }
    with open(os.path.join(out_dir, f"rank{rank}.json"), "w") as handle:
        json.dump(verdicts, handle)


def test_a_real_two_rank_fsdp2_step_takes_the_same_gradients_with_the_agreement_skipped(tmp_path):
    run_gloo_ranks(_worker, 2, str(tmp_path), pg_timeout=PG_TIMEOUT)
    for rank in range(2):
        verdicts = json.loads((tmp_path / f"rank{rank}.json").read_text())
        for family, verdict in verdicts.items():
            where = (rank, family, verdict)
            assert verdict["grads"] and verdict["base_count"] > 0, where
            assert verdict["skip_count"] == 0 and verdict["skip_equal"], where
            assert verdict["unmarked_count"] == verdict["base_count"] and verdict["unmarked_equal"], where
            assert verdict["deviating_count"] > 0 and verdict["deviating_equal"], where


def test_a_missing_model_or_one_that_takes_no_attribute_stays_unmarked():
    plain = object()
    mark_text_only_run(None)
    mark_text_only_run(plain)
    assert not hasattr(plain, fsdp.TEXT_ONLY_RUN_ATTR)
    marked = torch.nn.Linear(1, 1)
    mark_text_only_run(marked)
    assert getattr(marked, fsdp.TEXT_ONLY_RUN_ATTR) is True


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
