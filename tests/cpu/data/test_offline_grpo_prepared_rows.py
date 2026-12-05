#!/usr/bin/env python
"""Offline GRPO reads its rows back: the chat render and the tokenized splits are prepared once and published, so a
later launch of the same data and the same tokenizer maps nothing and reads the rows the run that wrote them built,
byte for byte.
"""

import os
from functools import partial
from types import SimpleNamespace

import pytest
from datasets import Dataset, DatasetDict, load_from_disk
from datasets import fingerprint as hf_fingerprint

import scripts.training.grpo.offline as offline_script
from halo.data.pipeline.coordinated_map import coordinated_dataset_transform
from halo.trainers.grpo.offline import group_rows

ROWS = 4


class TemplateTokenizer:
    """``<|role|>content<|end|>`` per message: enough to render a conversation and to split a completion off its
    prompt, which is all the render and the generation prep ask of a tokenizer."""

    bos_token = None
    eos_token_id = 2
    pad_token_id = 0

    def apply_chat_template(self, messages, tokenize=False, **kwargs):
        return "".join(f"<|{m['role']}|>{m['content']}<|end|>" for m in messages)


def offline_row(index: int) -> dict:
    return {
        "prompt": [{"role": "user", "content": f"question {index}"}],
        "completions": [
            [{"role": "assistant", "content": f"answer {index}a"}],
            [{"role": "assistant", "content": f"answer {index}b"}],
        ],
        "rewards": [1.0, 0.0],
    }


@pytest.fixture
def cache(tmp_path, monkeypatch):
    """An empty HF datasets cache and TMPDIR, with the raw splits on disk as a launch's load ranks leave them: a
    split whose rows are named by a cache file is one the prepared copy may key on."""
    tmpdir, cache_dir = tmp_path / "tmpdir", tmp_path / "hf_datasets"
    tmpdir.mkdir()
    monkeypatch.setenv("TMPDIR", str(tmpdir))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(cache_dir))
    monkeypatch.setattr(hf_fingerprint, "_TEMP_DIR_FOR_TEMP_CACHE_FILES", None)
    for split in ("train", "test"):
        Dataset.from_list([offline_row(i) for i in range(ROWS)]).save_to_disk(str(tmp_path / split))
    return cache_dir


def data_args(**overrides):
    fields = {
        "max_prompt_length": 16,
        "max_completion_length": 16,
        "advantage_method": "quantile_norm",
        "best_completion_emphasis": 0.0,
        "drop_degenerate_groups": False,
        "dataset_num_proc": 1,
    }
    return SimpleNamespace(**{**fields, **overrides})


def render_splits(tokenizer, cache):
    """The launch's render, published, from a fresh load of the raw splits."""
    splits = DatasetDict(
        {name: load_from_disk(os.path.join(os.path.dirname(str(cache)), name)) for name in ("train", "test")}
    )
    knobs = {"tools_field": None, "reasoning_effort_field": None}
    return coordinated_dataset_transform(
        splits,
        partial(offline_script._render_offline_splits, splits, tokenizer=tokenizer, template_knobs=knobs, num_proc=1),
        "test offline GRPO chat render",
        cache_key_extras={"tokenizer": tokenizer, **knobs},
    )


def test_a_later_launch_reads_the_rendered_splits_back(monkeypatch, cache):
    """The second publish of the same data maps nothing, and the rows it reads are the first one's, exactly."""
    tokenizer = TemplateTokenizer()
    first = render_splits(tokenizer, cache)
    assert first["train"][0]["prompt"] == "<|user|>question 0<|end|>"
    assert first["train"][0]["completions"] == ["<|assistant|>answer 0a<|end|>", "<|assistant|>answer 0b<|end|>"]

    monkeypatch.setattr(
        offline_script, "_render_offline_splits", lambda *a, **k: pytest.fail("the rendered splits were mapped again")
    )
    second = render_splits(tokenizer, cache)

    assert isinstance(second, DatasetDict)
    for name in ("train", "test"):
        assert second[name].data.table.equals(first[name].data.table), f"{name} rows moved on the read-back path"


def test_a_changed_template_knob_keys_its_own_prepared_copy(monkeypatch, cache):
    """The copy is keyed on what the render reads, so a run asking for another template column maps again."""
    tokenizer = TemplateTokenizer()
    render_splits(tokenizer, cache)
    mapped = []
    monkeypatch.setattr(
        offline_script,
        "_render_offline_splits",
        lambda dataset, **kwargs: mapped.append(dataset) or dataset,
    )
    splits = DatasetDict(
        {name: load_from_disk(os.path.join(os.path.dirname(str(cache)), name)) for name in ("train", "test")}
    )
    coordinated_dataset_transform(
        splits,
        partial(
            offline_script._render_offline_splits,
            splits,
            tokenizer=tokenizer,
            template_knobs={"tools_field": "tools", "reasoning_effort_field": None},
            num_proc=1,
        ),
        "test offline GRPO chat render",
        cache_key_extras={"tokenizer": tokenizer, "tools_field": "tools", "reasoning_effort_field": None},
    )
    assert mapped, "a knob the render reads left the previous copy in place"


def fake_tokenized_split(dataset, name, *, num_proc, tokenize_kwargs):
    """The expansion, without a tokenizer: one row per group, which is what the published copy holds."""
    return Dataset.from_dict(
        {
            "prompt_input_ids": [[index] for index in range(len(dataset))],
            "completion_input_ids": [[index, 1] for index in range(len(dataset))],
            "group_id": list(range(len(dataset))),
            "group_size": [2] * len(dataset),
            "advantage": [0.5] * len(dataset),
        }
    )


def tokenize_once(monkeypatch, cache, **arg_overrides):
    """``tokenize_offline_splits`` on the rendered splits, with the expansion stubbed out."""
    monkeypatch.setattr(group_rows, "_tokenize_split", fake_tokenized_split)
    splits = DatasetDict(
        {name: load_from_disk(os.path.join(os.path.dirname(str(cache)), name)) for name in ("train", "test")}
    )
    return group_rows.tokenize_offline_splits(
        splits["train"], splits["test"], data_args(**arg_overrides), TemplateTokenizer(), None, None
    )


def test_a_later_launch_reads_the_tokenized_splits_back(monkeypatch, cache):
    """The expansion runs once, and the read-back copy is the one the writing launch built, split by split."""
    built = tokenize_once(monkeypatch, cache)
    assert built[0]["group_id"] == list(range(ROWS))

    monkeypatch.setattr(group_rows, "_tokenize_split", lambda *a, **k: pytest.fail("the splits were expanded again"))
    read_back = tokenize_once(monkeypatch, cache)

    for name, (first, second) in {"train": (built[0], read_back[0]), "eval": (built[1], read_back[1])}.items():
        assert second.data.table.equals(first.data.table), f"{name} rows moved on the read-back path"


def test_a_degenerate_copy_read_back_from_disk_is_refused(monkeypatch, cache):
    """The refusal reads the prepared copy, so a launch that maps nothing still refuses an all-degenerate dataset."""
    monkeypatch.setattr(group_rows, "_tokenize_split", lambda *a, **k: pytest.fail("the splits were expanded again"))
    monkeypatch.setattr(
        group_rows,
        "coordinated_dataset_transform",
        lambda *a, **k: DatasetDict({"train": Dataset.from_dict({"group_id": []})}),
    )
    splits = DatasetDict(
        {name: load_from_disk(os.path.join(os.path.dirname(str(cache)), name)) for name in ("train", "test")}
    )
    with pytest.raises(ValueError, match="removed every training group"):
        group_rows.tokenize_offline_splits(
            splits["train"], None, data_args(drop_degenerate_groups=True), TemplateTokenizer(), None, None
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
