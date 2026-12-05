#!/usr/bin/env python
"""Every Gemma lever switch off leaves the module graph and the dispatch the gemma-short-input branch has: the tiny
composite's graph digest, the rotary function the family patch leaves, the optimizer's launch width per capability and
the head request the dispatch makes are the recorded ones, and the step is bit equal to upstream's."""

from pathlib import Path

import pytest
import torch
import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling

from halo.model_loading.liger.flce_head import kernel_serves
from halo.model_loading.model_preparation import apply_family_patches
from tests.common.gemma_switch_record import SWITCHES, switch_off_record, tiny_gemma_model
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
        "head_attr": "None",
    },
    "launch_width": {"10.0": 256, "10.3": 256, "12.0": 1, "8.0": 1, "9.0": 1},
    "rotary": "transformers.models.gemma4.modeling_gemma4.apply_rotary_pos_emb",
}


def test_every_switch_off_leaves_gemma_short_inputs_graph_and_dispatch():
    assert GOLDEN, "record the golden from gemma-short-input first"
    assert switch_off_record() == GOLDEN


def _rotary_inputs():
    generator = torch.Generator().manual_seed(1)
    x = torch.randn(2, 5, 4, 8, generator=generator).to(torch.bfloat16)
    table = torch.randn(2, 5, 8, generator=generator).to(torch.bfloat16)
    return x, table, table.flip(-1)


@pytest.mark.parametrize("spelling", [None, "", "0", "off", "false"])
def test_the_rotary_dispatcher_never_calls_the_kernel_with_the_switch_off(monkeypatch, spelling):
    apply_family_patches(tiny_gemma_model().config, "sdpa")
    patched = gemma4_modeling.apply_rotary_pos_emb
    upstream = patched.__wrapped__
    if spelling is None:
        monkeypatch.delenv("HALO_GEMMA4_FUSED_QKV", raising=False)
    else:
        monkeypatch.setenv("HALO_GEMMA4_FUSED_QKV", spelling)
    monkeypatch.setattr("halo.models.families.gemma4_attention.rotary_exact", lambda *args: pytest.fail("kernel ran"))
    x, cos, sin = _rotary_inputs()
    assert torch.equal(patched(x, cos, sin, 2), upstream(x, cos, sin, 2))


def test_a_training_step_with_every_switch_off_equals_the_step_with_upstreams_rotary(monkeypatch):
    for name in SWITCHES:
        monkeypatch.delenv(name, raising=False)
    apply_family_patches(tiny_gemma_model().config, "sdpa")
    patched = gemma4_modeling.apply_rotary_pos_emb
    ids = torch.randint(1, 100, (2, 12), generator=torch.Generator().manual_seed(2))
    inputs = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": ids.clone()}

    def step() -> tuple[torch.Tensor, dict]:
        model = tiny_gemma_model().train()
        loss = model(**inputs).loss
        loss.backward()
        return loss.detach(), {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

    ours = step()
    monkeypatch.setattr(gemma4_modeling, "apply_rotary_pos_emb", patched.__wrapped__)
    upstream = step()
    assert torch.equal(ours[0], upstream[0])
    assert ours[1].keys() == upstream[1].keys()
    assert all(torch.equal(ours[1][name], upstream[1][name]) for name in ours[1])


def test_the_head_kernel_never_serves_rows_off_cuda():
    hidden = torch.zeros(4, 8, dtype=torch.bfloat16, requires_grad=True)
    weight = torch.zeros(16, 8, dtype=torch.bfloat16, requires_grad=True)
    assert kernel_serves(hidden, weight) is False


def test_the_judged_command_and_setup_name_no_switch():
    """The arms set the switches; the entry's own command and setup script never do."""
    text = "\n".join(path.read_text() for path in sorted(Path(REPO_ROOT, "competition").glob("*")) if path.is_file())
    assert [name for name in SWITCHES if name in text] == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
