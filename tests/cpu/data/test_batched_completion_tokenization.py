#!/usr/bin/env python3
"""A fast tokenizer takes a row's completions as one batch call, and the ids are those of one call per completion, cut
at the same place from the same side; a tokenizer that is not fast is still called once per text."""

import copy

import pytest

from halo.data.pipeline.prompt_completion import tokenize_prompt_completions
from halo.data.turn_markers import lacks_terminator
from tests.common.models import QWEN3_0_6B
from tests.common.offline_grpo import make_offline_tokenizer
from tests.common.tokenizers import load_cached_tokenizer

TEXTS = (
    "yes red",
    "no blue maybe red green and a few unknown tokens like zzz qqq",
    "",
    "red " * 40,
    "green blue",
)
QWEN_TEXTS = (
    "\nFour<|im_end|>\n",
    "Five is the answer, which is not a number a model should round: 4.0000001 and 日本語 text.",
    "def f(x):\n    return x * 2\n",
    " leading space and trailing  ",
    "",
)
EOS_IDS = frozenset({1})  # "<eos>" of the offline tokenizer


def run(tokenizer, texts, **kwargs):
    arguments = {
        "max_prompt_length": 12,
        "max_completion_length": None,
        "truncation_mode": "keep_end",
        "joint_boundary": False,
        "eos_token_ids": EOS_IDS,
    } | kwargs
    return tokenize_prompt_completions("question red answer", texts, tokenizer, **arguments)


def per_text(tokenizer, texts, cap, eos_ids):
    """What the loop of single calls stores: each text alone, closed with EOS when it ends without one, then cut."""
    options = {"truncation": cap is not None, "max_length": cap, "add_special_tokens": False}
    rows = []
    for text in texts:
        ids = tokenizer(text, **options)["input_ids"]
        ids = ids + [tokenizer.eos_token_id] if lacks_terminator(ids, tokenizer, eos_ids) else ids
        rows.append(ids if cap is None else ids[:cap])
    return rows


@pytest.mark.parametrize("cap", [None, 3, 8, 1000])
@pytest.mark.parametrize("side", ["right", "left"])
def test_the_batch_call_gives_the_ids_of_one_call_per_completion(cap, side):
    tokenizer = copy.deepcopy(make_offline_tokenizer())
    tokenizer.truncation_side = side
    assert tokenizer.is_fast
    calls = []
    original = type(tokenizer).__call__

    def counting(self, text, *args, **kwargs):
        calls.append(text)
        return original(self, text, *args, **kwargs)

    type(tokenizer).__call__ = counting
    try:
        _, completion_ids = run(tokenizer, list(TEXTS), max_completion_length=cap)
    finally:
        type(tokenizer).__call__ = original
    # One call for the prompt, one batch call for the five completions.
    assert [isinstance(call, list) for call in calls] == [False, True]
    assert completion_ids == per_text(tokenizer, TEXTS, cap, EOS_IDS)


@pytest.mark.parametrize("side", ["right", "left"])
def test_a_real_tokenizer_batch_equals_the_loop(side):
    tokenizer = copy.deepcopy(load_cached_tokenizer(QWEN3_0_6B))
    tokenizer.truncation_side = side
    assert tokenizer.is_fast
    im_end = frozenset({151645})
    for cap in (None, 4, 16):
        batched = run(tokenizer, list(QWEN_TEXTS), max_completion_length=cap, eos_token_ids=im_end)
        assert batched[1] == per_text(tokenizer, QWEN_TEXTS, cap, im_end)


def test_a_tokenizer_that_is_not_fast_is_called_per_text():
    calls = []

    class SlowTokenizer:
        bos_token_id = 1
        eos_token_id = 1
        model_max_length = 100

        def __call__(self, text, add_special_tokens=True, truncation=False, max_length=None):
            assert isinstance(text, str), "a tokenizer that is not fast was handed a batch"
            calls.append(text)
            return {"input_ids": [ord(char) for char in text]}

        def decode(self, ids):
            return "".join(chr(token_id) for token_id in ids)

    _, completion_ids = run(SlowTokenizer(), ["ab", "cd"], max_prompt_length=None)
    assert calls[:3] == ["question red answer", "ab", "cd"]
    assert completion_ids == [[97, 98, 1], [99, 100, 1]]


def test_one_completion_and_none_take_the_per_text_path():
    tokenizer = make_offline_tokenizer()
    assert run(tokenizer, ["yes red"])[1] == per_text(tokenizer, ["yes red"], None, EOS_IDS)
    assert run(tokenizer, [])[1] == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
