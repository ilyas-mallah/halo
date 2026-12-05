#!/usr/bin/env python
"""``HALO_ROUTE_SORT_NARROW_KEYS``: the placement kernel with 32 bit keys is the stock sort's integers, bit for bit, on
every reference receive, and launches only the binaries its warm-up compiled. Each probe is a fresh process with the
switch set before ``halo`` imports, under Triton's interpreter."""

import pytest

from tests.common.repo import probe_findings

_MARKER = "ROUTE_SORT_MISMATCHES:"
# 64-slot blocks and one-block scan chunks: every receive spans several blocks and the scan carries offsets across
# chunks.
_TILINGS = {"launch": "", "many_blocks": "moe_route_sort._BLOCK_SLOTS = 64\nmoe_route_sort._SCAN_TILE = 1\n"}
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
os.environ["HALO_ROUTE_SORT_NARROW_KEYS"] = {switch!r}
from halo.kernels import moe_route_sort
assert moe_route_sort.ROUTE_SORT_NARROW_KEYS is {expected}
assert (moe_route_sort._place_kernel is moe_route_sort._place_kernel_narrow) is {expected}
{setup}from tests.common.route_sort_reference import {check}
print({marker!r} + "|".join({check}({args})))
"""


def _probe(check: str, *, switch: str = "1", expected: bool = True, setup: str = "", args: str = "") -> list[str]:
    source = _PROBE.format(switch=switch, expected=expected, setup=setup, check=check, marker=_MARKER, args=args)
    return probe_findings(source, _MARKER)


@pytest.mark.parametrize("tiling", _TILINGS)
def test_the_narrow_sort_matches_the_torch_construction(tiling):
    assert _probe("counting_sort_mismatches", setup=_TILINGS[tiling], args='"cpu"') == []


def test_the_comparison_holds_its_controls_under_the_switch():
    assert _probe("control_findings") == []


def test_every_dispatch_size_launches_the_binaries_the_narrow_warm_up_compiled():
    assert _probe("launch_key_findings", setup=_TILINGS["many_blocks"]) == []


def test_every_receive_size_backward_launches_only_kernels_the_narrow_warm_up_loaded():
    assert _probe("backward_kernel_findings", setup=_TILINGS["many_blocks"]) == []


def test_the_switch_off_keeps_the_stock_kernel():
    assert _probe("counting_sort_mismatches", switch="0", expected=False, args='"cpu"') == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
