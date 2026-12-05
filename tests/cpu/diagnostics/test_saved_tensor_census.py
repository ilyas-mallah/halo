"""``scripts/profiling/saved_tensor_census.py`` on a tiny model with Inkling-2-Mini's structure: its tally of what one
looped call saves agrees with the arithmetic of the tensors, before and after the saved-set changes."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import halo.kernels.grouped_mm as grouped_mm_module
import halo.models.families.inkling2_message_read as message_read
from scripts.profiling import saved_tensor_census as census

TOKENS = 12
HIDDEN, WIDTH, TOP_K = (
    census.DIMS["tiny"][key] for key in ("hidden_size", "moe_intermediate_size", "num_experts_per_tok")
)
LOOPED_CALLS = range(18, 42)
BF16, FP32 = 2, 4


def _census(monkeypatch, *, min_save: bool, shared_read: bool, checkpoint: bool = False) -> dict[int, dict[str, int]]:
    monkeypatch.setattr(grouped_mm_module, "_GROUPED_MM_MIN_SAVE", min_save)
    monkeypatch.setattr(message_read, "_SHARED_MESSAGE_READ", shared_read)
    result = census.run(SimpleNamespace(dims="tiny", tokens=TOKENS, cuda_save_sets=False, checkpoint=checkpoint))
    return {int(call): roles for call, roles in result["calls"].items()}


def test_an_unchecked_call_saves_the_sorted_tokens_and_the_glu_output_unless_the_weight_is_frozen(monkeypatch):
    before = _census(monkeypatch, min_save=False, shared_read=False)
    after = _census(monkeypatch, min_save=True, shared_read=False)
    for call in LOOPED_CALLS:
        assert before[call]["expert: sorted tokens"] == TOKENS * TOP_K * HIDDEN * BF16
        assert before[call]["expert: GLU output"] == TOKENS * TOP_K * WIDTH * BF16
        assert before[call]["expert: expert output"] == TOKENS * TOP_K * HIDDEN * BF16
        assert "expert: sorted tokens" not in after[call] and "expert: GLU output" not in after[call]
        assert after[call]["expert: expert output"] == before[call]["expert: expert output"]


def test_a_checkpointed_looped_call_keeps_its_messages_and_their_read_unless_the_read_is_shared(monkeypatch):
    eager = _census(monkeypatch, min_save=True, shared_read=False, checkpoint=True)
    shared = _census(monkeypatch, min_save=True, shared_read=True, checkpoint=True)
    stack = TOKENS * 2 * HIDDEN * FP32  # the previous block and the hidden state, in fp32
    for call in LOOPED_CALLS:
        assert eager[call]["checkpoint input: messages"] == TOKENS * 4 * HIDDEN * FP32
        assert eager[call]["message read: stack, norm, weights"] >= 2 * stack
    kept = sum(shared[call].get("checkpoint input: messages", 0) for call in LOOPED_CALLS)
    assert kept == 2 * stack  # one normed stack per pass, 12 calls each
    assert sum(shared[call].get("message read: stack, norm, weights", 0) for call in LOOPED_CALLS) < stack


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
