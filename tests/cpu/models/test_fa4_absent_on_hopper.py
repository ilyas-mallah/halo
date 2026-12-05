#!/usr/bin/env python
"""The Hopper image carries no ``flash_attn.cute`` (the Dockerfile removes it), so a run on an H200 must never reach for
FA4, and the entry-point wrappers must decline quietly where it is absent."""

import sys
from unittest.mock import patch

import pytest

from halo.models.attention import fa4_entry_points, gpt_oss_sinks
from halo.models.attention import selection as attention_mod


def test_a_hopper_gpu_detects_fa3_without_importing_fa4():
    probed: list[str] = []

    def kernel(attn_impl, **_):
        probed.append(attn_impl)
        return object()

    with (
        patch.object(attention_mod.torch.cuda, "is_available", lambda: True),
        patch.object(attention_mod.torch.cuda, "get_device_capability", lambda *a, **k: (9, 0)),
        patch.object(attention_mod, "flash_kernel", side_effect=kernel),
        patch.dict(sys.modules, {"flash_attn.cute": None}),
    ):
        assert attention_mod._detect_attention_impl() == "flash_attention_3"
    assert probed == ["flash_attention_3"]


def test_the_fa4_entry_point_wrappers_decline_where_flash_attn_cute_is_absent():
    with (
        patch.object(fa4_entry_points, "ensure_fa4_kernel_cache_env", lambda: None),
        patch.dict(sys.modules, {"flash_attn.cute": None}),
    ):
        assert gpt_oss_sinks.install_fa4_trainable_sink_rescale() is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
