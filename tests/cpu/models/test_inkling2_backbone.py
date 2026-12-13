"""The certified entry of Inkling 2's text backbone: the same hidden states as upstream's forward, with the host reads of
the masks, the far-key test and the convolution taps made once, and no certificate for a row that is not one document."""

from __future__ import annotations

import pytest
import torch

from halo.models.attention import inkling2_far_attention as far
from halo.models.attention.inkling2_far_attention import ONE_DOCUMENT_ATTR
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX, register_inkling2_relative_flex
from halo.models.families import inkling2 as family
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.families.inkling2_backbone import certify_inputs
from tests.cpu.models.test_inkling2_relative_flex import (
    FAMILIES,
    LENGTH,
    _ids,
    _model,
    _packed_positions,
    kernel_on_cpu,
)

# What Mini's trainer hands the text model beside its inputs: the loss flags TRL adds, and the legacy cache name.
TRAINER_KWARGS = {"return_token_accuracy": True, "use_token_scaling": False, "cache": None}


@pytest.fixture(autouse=True)
def patched_family():
    apply_inkling2_patches()
    register_inkling2_relative_flex()


@pytest.fixture
def host_reads(monkeypatch):
    """Counts the tensors tested as booleans: the reads of ``(x == 0).all()`` the masks and the far test make. (A CPU
    run's compiled flex call also calls ``item`` in Dynamo's guards, which no CUDA read does.)"""
    reads = []
    real_bool = torch.Tensor.__bool__
    monkeypatch.setattr(torch.Tensor, "__bool__", lambda self: reads.append(1) or real_bool(self))
    return reads


def _hidden(model, *, certified: bool, **kwargs) -> torch.Tensor:
    model.config._attn_implementation = INKLING2_RELATIVE_FLEX
    text = model.model
    forward = type(text).forward if certified else type(text).forward.__wrapped__
    with torch.no_grad(), kernel_on_cpu():
        return forward(text, input_ids=_ids(model, 1, LENGTH), use_cache=False, **kwargs).last_hidden_state


@pytest.mark.parametrize("family_name", FAMILIES)
@pytest.mark.parametrize("supplied", ["nothing", "positions", "all_ones_mask", "trainer"])
def test_a_certified_forward_is_upstream_bit_for_bit(family_name, supplied):
    model = _model(family=family_name)
    kwargs = {
        "nothing": {},
        "positions": {"position_ids": torch.arange(LENGTH).unsqueeze(0)},
        "all_ones_mask": {"attention_mask": torch.ones(1, LENGTH, dtype=torch.long)},
        "trainer": {"attention_mask": torch.ones(1, LENGTH, dtype=torch.long), **TRAINER_KWARGS},
    }[supplied]
    assert torch.equal(_hidden(model, certified=True, **kwargs), _hidden(model, certified=False, **kwargs))


def test_the_trainers_forward_reads_the_device_once_where_upstream_reads_it_three_times(host_reads):
    model = _model(family="inkling2_loop_text")
    kwargs = {"attention_mask": torch.ones(1, LENGTH, dtype=torch.long), **TRAINER_KWARGS}
    _hidden(model, certified=False, **kwargs)
    upstream_reads = len(host_reads)
    host_reads.clear()
    _hidden(model, certified=True, **kwargs)
    assert upstream_reads >= 3
    assert len(host_reads) == 1  # the all-ones test of the mask, which the layers then never repeat


def test_a_forward_with_no_mask_reads_the_device_not_at_all(host_reads):
    _hidden(_model(family="inkling2_loop_text"), certified=True)
    assert len(host_reads) == 0


def test_supplied_positions_are_read_once(host_reads):
    _hidden(_model(family="inkling2_loop_text"), certified=True, position_ids=torch.arange(LENGTH).unsqueeze(0))
    assert len(host_reads) == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"position_ids": _packed_positions((20, LENGTH - 20))},
        {"position_ids": torch.arange(1, LENGTH + 1).unsqueeze(0)},
        {"attention_mask": torch.tensor([[0] * 5 + [1] * (LENGTH - 5)])},
    ],
    ids=["packed", "shifted", "padded"],
)
def test_a_row_that_is_not_one_unpadded_document_gets_no_certificate(kwargs):
    model = _model(family="inkling2_loop_text")
    expected = _hidden(model, certified=False, **kwargs)
    assert torch.equal(_hidden(model, certified=True, **kwargs), expected)
    positions = kwargs.get("position_ids")
    if positions is not None:
        assert not getattr(positions, ONE_DOCUMENT_ATTR, False)


def test_a_cache_or_a_use_cache_forward_is_left_alone():
    model = _model(family="inkling2_loop_text")
    ids = _ids(model, 1, LENGTH)
    assert certify_inputs(model.model, ids, None, None, object(), None, False, {}) is None
    assert certify_inputs(model.model, ids, None, None, None, None, True, {}) is None
    assert certify_inputs(model.model, ids, None, None, None, None, False, {"past_key_values": object()}) is None


def test_an_eager_forward_is_not_certified_because_it_reads_the_masks():
    model = _model()
    model.config._attn_implementation = "eager"
    assert certify_inputs(model.model, _ids(model, 1, LENGTH), None, None, None, None, False, {}) is None


def test_a_certified_row_is_not_read_by_the_far_test_or_the_taps(host_reads):
    positions = torch.arange(LENGTH).unsqueeze(0)
    model = _model()
    model.config._attn_implementation = INKLING2_RELATIVE_FLEX
    assert certify_inputs(model.model, _ids(model, 1, LENGTH), None, positions, None, None, False, {}) is positions
    assert far._is_one_document(positions)
    assert family.crossing_taps(positions, 4) == ()
    assert len(host_reads) == 1  # the certificate's own read
    host_reads.clear()
    packed = _packed_positions()
    assert not far._is_one_document(packed)
    assert family.crossing_taps(packed, 4) != ()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
