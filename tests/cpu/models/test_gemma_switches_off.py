#!/usr/bin/env python
"""Every Gemma lever switch off leaves the module graph and the dispatch the gemma-short-input branch has: the tiny
composite's graph digest, the rotary function the load leaves, the optimizer's launch width per capability and the
head request the dispatch makes are the recorded ones."""

from pathlib import Path

import pytest

from tests.common.gemma_switch_record import SWITCHES, switch_off_record
from tests.common.repo import REPO_ROOT

# The record `switch_off_record` returns on gemma-short-input 2582f561 (the same function, run against that tree).
GOLDEN = {
    "family_patches": "'sdpa'",
    "graph": {
        "modules": 105,
        "modules_sha": "076d84d175506ec00ef5a487b6c1dfce9ce4562b0523811ea5737a2cd988ab61",
        "parameters": 68,
        "parameters_sha": "5c6daee060e368bfc8da3def8561812ff4bed0a073313b07c3f1f91b3671eca4",
    },
    "head_request": {
        "flags": [
            ["cross_entropy", "True"],
            ["fused_linear_cross_entropy", "False"],
            ["geglu", "True"],
            ["rms_norm", "True"],
            ["rope", "False"],
        ],
    },
    "launch_width": {"10.0": 256, "10.3": 256, "12.0": 1, "8.0": 1, "9.0": 1},
    "rotary": "transformers.models.gemma4.modeling_gemma4.apply_rotary_pos_emb",
}


def test_every_switch_off_leaves_gemma_short_inputs_graph_and_dispatch():
    assert GOLDEN, "record the golden from gemma-short-input first"
    assert switch_off_record() == GOLDEN


# The exports the head freeze admitted into the entry's own command: the judged command turns these
# on itself; every other switch stays unset there and is set by the arms alone.
ADMITTED_IN_COMMAND = ("HALO_GEMMA_ADAMW_HOPPER", "CUDA_DEVICE_MAX_CONNECTIONS")


def test_the_judged_command_and_setup_name_no_switch():
    """The arms set the switches; the entry's own command names only the levers the freeze admitted."""
    text = "\n".join(path.read_text() for path in sorted(Path(REPO_ROOT, "competition").glob("*")) if path.is_file())
    assert [name for name in SWITCHES if name in text and name not in ADMITTED_IN_COMMAND] == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
