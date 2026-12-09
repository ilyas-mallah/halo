#!/usr/bin/env python
"""SMPO's padding-free row on Gemma 4: the gate admits `sdpa_flex_sliding` (512-wide global heads, no flash kernel) and
refuses plain sdpa, and every document's mean log-prob from the one flattened `[1, total]` forward equals the same
document run alone (a tiny Gemma 4, fp32, sliding window of 64)."""

import pytest
import torch

from halo.data.collators.collator_rules import reject_dense_attention_rows
from halo.distributed.parallelism_config import ParallelismConfig
from halo.models.attention.sdpa_flex_sliding import SDPA_FLEX_SLIDING
from halo.models.segment_markers import segment_markers_for
from halo.trainers.preference.preference_rules import padding_free_refusal
from tests.common.segment_isolation import INIT_RANGE, PAD_ID, SEED, lone_document_logps, preference_batch
from tests.common.smpo_trainer import smpo_trainer
from tests.common.tiny_models import TINY_MOE_VLM_FAMILIES, tiny_family_model

ISOLATION_TOL = 1e-5


def _gemma4():
    torch.manual_seed(SEED)
    model = tiny_family_model(TINY_MOE_VLM_FAMILIES["gemma4"], overrides={"initializer_range": INIT_RANGE}).eval()
    model.set_experts_implementation("eager")
    return model


def test_the_gate_admits_the_flex_attention_gemma_4_resolves_to_and_refuses_plain_sdpa():
    model = _gemma4()
    config = model.config
    assert padding_free_refusal(config, ParallelismConfig(), is_vlm=False, attn_impl=SDPA_FLEX_SLIDING) is None
    reason = padding_free_refusal(config, ParallelismConfig(), is_vlm=False, attn_impl="sdpa")
    assert reason is not None and "sdpa_flex_sliding" in reason
    assert "VLM" in padding_free_refusal(config, ParallelismConfig(), is_vlm=True, attn_impl=SDPA_FLEX_SLIDING)
    reject_dense_attention_rows(config, SDPA_FLEX_SLIDING, padding_free=True, packing=False)


def test_padding_free_documents_match_their_lone_forward_on_gemma_4():
    model = _gemma4()
    model.config._attn_implementation = "sdpa"  # CPU: the flex kernels are CUDA; the document mask is the same
    model.config.get_text_config()._attn_implementation = "sdpa"
    trainer = smpo_trainer(pad_token_id=PAD_ID, padding_free=True)
    trainer._segment_markers = segment_markers_for(model.config)
    with torch.no_grad():
        out = trainer.concatenated_forward(model, preference_batch())
    logps = torch.cat([out["chosen_logps"], out["rejected_logps"]])
    drift = (logps - lone_document_logps(model)).abs().max().item()
    assert drift <= ISOLATION_TOL, f"a document's padding-free log-prob moved by {drift:.3e} from its lone forward"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
