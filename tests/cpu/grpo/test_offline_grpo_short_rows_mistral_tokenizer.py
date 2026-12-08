#!/usr/bin/env python
"""Offline GRPO's shortest rows on the real Mistral Small 4 tokenizer: a one-token prompt, an empty or one-token
completion and an empty prompt. Needs the tokenizer file offline (``HF_HUB_CACHE`` or ``HF_HOME``), else skips."""

import os
from pathlib import Path

import pytest
from transformers import AutoTokenizer

from halo.data.collators.offline_grpo import OfflineGRPODataCollatorWithPadding
from halo.trainers.grpo.offline.group_rows import tokenize_offline_grpo_rows

MISTRAL = "models--mistralai--Mistral-Small-4-119B-2603"


def _snapshot() -> Path | None:
    roots = [os.environ.get("HF_HUB_CACHE"), os.path.join(os.environ.get("HF_HOME", "~/.cache/huggingface"), "hub")]
    for root in filter(None, roots):
        found = sorted((Path(root).expanduser() / MISTRAL / "snapshots").glob("*/tokenizer.json"))
        if found:
            return found[0].parent
    return None


pytestmark = pytest.mark.skipif(_snapshot() is None, reason="the Mistral Small 4 tokenizer is not in the offline hub")


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(_snapshot())


def _rows(tokenizer, prompts, completions, *, max_prompt_length=512, max_completion_length=6144):
    batch = {
        "prompt": prompts,
        "completions": completions,
        "rewards": [[float(n) for n in range(len(group))] for group in completions],
    }
    return tokenize_offline_grpo_rows(
        batch,
        list(range(len(prompts))),
        processing_class=tokenizer,
        max_prompt_length=max_prompt_length,
        max_completion_length=max_completion_length,
        advantage_method="z_norm",
        best_completion_emphasis=0.0,
        eos_token_ids=frozenset({tokenizer.eos_token_id}),
    )


def test_an_empty_completion_text_becomes_one_eos_token_and_a_one_token_prompt_stays_one(tokenizer):
    eos = tokenizer.eos_token_id
    rows = _rows(tokenizer, ["a", "Hello world"], [["", "x"], [" ", "ok"]])
    assert [len(ids) for ids in rows["prompt_input_ids"]] == [1, 1, 2, 2]
    assert rows["completion_input_ids"][0] == [eos], "an empty completion is closed by the end of sequence token"
    assert all(ids[-1] == eos for ids in rows["completion_input_ids"])
    assert [len(ids) for ids in rows["completion_input_ids"]] == [1, 2, 2, 2]
    # The collator pads these as they are: the EOS completion is a real, supervised token, not a substituted pad.
    batch = OfflineGRPODataCollatorWithPadding(pad_token_id=tokenizer.pad_token_id)(
        [{key: rows[key][i] for key in rows} for i in range(4)]
    )
    assert batch["completion_attention_mask"].tolist() == [[1, 0], [1, 1], [1, 1], [1, 1]]
    assert batch["prompt_attention_mask"].tolist() == [[0, 1], [0, 1], [1, 1], [1, 1]]


def test_a_prompt_with_no_tokens_is_refused_before_any_step(tokenizer):
    with pytest.raises(ValueError, match="tokenizes to no tokens"):
        _rows(tokenizer, [""], [["a", "b"]])


def test_a_completion_cut_to_one_token_keeps_no_eos_and_a_long_prompt_keeps_its_end(tokenizer):
    long_prompt = " ".join(["word"] * 700)
    rows = _rows(tokenizer, [long_prompt], [["hello there", "yes"]], max_completion_length=1)
    assert [len(ids) for ids in rows["completion_input_ids"]] == [1, 1]
    assert all(ids[0] != tokenizer.eos_token_id for ids in rows["completion_input_ids"])
    full = tokenizer(long_prompt, add_special_tokens=False)["input_ids"]
    assert len(full) > 512 and rows["prompt_input_ids"][0] == full[-512:] == rows["prompt_input_ids"][1]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
