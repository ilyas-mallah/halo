#!/usr/bin/env python
"""A second launch of the offline GRPO row reads the prepared rows back instead of running its four dataset map
passes, and the micro-batches it collates from them are the ones a fresh map of the same rows collates, digest for
digest. The fresh side is the path this branch replaced: ``coordinated_map`` of the render, then of the tokenization.
"""

import hashlib
import os
from functools import partial
from types import SimpleNamespace

import pytest
from datasets import Dataset, DatasetDict, load_from_disk
from datasets import fingerprint as hf_fingerprint

import scripts.training.grpo.offline as offline_script
from halo.data.collators.offline_grpo import OfflineGRPODataCollatorWithPadding
from halo.data.pipeline.coordinated_map import coordinated_dataset_transform, coordinated_map
from halo.trainers.grpo.offline import group_rows
from tests.common.offline_grpo import make_offline_tokenizer

GROUPS = 6
MICRO_BATCH = 3
KNOBS = {"tools_field": None, "reasoning_effort_field": None}
WORDS = ("red", "blue", "green", "cat", "dog", "sun")


class TemplateTokenizer:
    """``<|role|>content<|end|>`` per message, enough for the render."""

    bos_token = None
    eos_token_id = 2
    pad_token_id = 0

    def apply_chat_template(self, messages, tokenize=False, **kwargs):
        return "".join(f"<|{m['role']}|>{m['content']}<|end|>" for m in messages)


def offline_row(index: int) -> dict:
    word, other = WORDS[index % len(WORDS)], WORDS[(index + 1) % len(WORDS)]
    return {
        "prompt": [{"role": "user", "content": f"question {word} answer"}],
        "completions": [
            [{"role": "assistant", "content": f"yes {word}"}],
            [{"role": "assistant", "content": f"no {other} maybe {word}"}],
        ],
        "rewards": [1.0, -1.0],
    }


@pytest.fixture
def cache(tmp_path, monkeypatch):
    """An empty HF datasets cache with the raw splits on disk as a launch's load ranks leave them."""
    tmpdir, cache_dir = tmp_path / "tmpdir", tmp_path / "hf_datasets"
    tmpdir.mkdir()
    monkeypatch.setenv("TMPDIR", str(tmpdir))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(cache_dir))
    monkeypatch.setattr(hf_fingerprint, "_TEMP_DIR_FOR_TEMP_CACHE_FILES", None)
    for split in ("train", "test"):
        Dataset.from_list([offline_row(i) for i in range(GROUPS)]).save_to_disk(str(tmp_path / split))
    return tmp_path


def raw_splits(root) -> DatasetDict:
    return DatasetDict({name: load_from_disk(os.path.join(str(root), name)) for name in ("train", "test")})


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


def launch(root, render_tokenizer, token_tokenizer):
    """What one launch of ``offline.py`` runs for the rows: the published render, then the published expansion."""
    splits = raw_splits(root)
    rendered = coordinated_dataset_transform(
        splits,
        partial(
            offline_script._render_offline_splits,
            splits,
            tokenizer=render_tokenizer,
            template_knobs=KNOBS,
            num_proc=1,
        ),
        "offline GRPO chat render",
        cache_key_extras={"tokenizer": render_tokenizer, **KNOBS},
    )
    return group_rows.tokenize_offline_splits(
        rendered["train"], rendered["test"], data_args(), token_tokenizer, None, None
    )


def fresh_map(root, render_tokenizer, token_tokenizer):
    """The pre-cut path: a coordinated map of the render, then of the expansion, with nothing published or read back."""
    splits = raw_splits(root)
    args = data_args()
    tokenize_kwargs = {
        "processing_class": token_tokenizer,
        "max_prompt_length": args.max_prompt_length,
        "max_completion_length": args.max_completion_length,
        "advantage_method": args.advantage_method,
        "best_completion_emphasis": args.best_completion_emphasis,
        "eos_token_ids": frozenset({token_tokenizer.eos_token_id}),
        "drop_degenerate_groups": False,
    }
    out = []
    for name in ("train", "test"):
        rendered = coordinated_map(
            splits[name],
            partial(offline_script.render_offline_grpo_row, tokenizer=render_tokenizer, **KNOBS),
            desc="Applying chat templates",
            num_proc=1,
        )
        out.append(
            coordinated_map(
                rendered,
                group_rows.tokenize_offline_grpo_rows,
                num_proc=1,
                remove_columns=rendered.column_names,
                desc="Tokenizing and expanding",
                batched=True,
                batch_size=32,
                with_indices=True,
                fn_kwargs=tokenize_kwargs,
            )
        )
    return tuple(out)


def batch_digests(dataset, pad_token_id) -> list[str]:
    """One sha256 per micro-batch of the collator, over every tensor it returns, in order."""
    collate = OfflineGRPODataCollatorWithPadding(pad_token_id=pad_token_id)
    digests = []
    for start in range(0, len(dataset), MICRO_BATCH):
        batch = collate([dataset[i] for i in range(start, min(start + MICRO_BATCH, len(dataset)))])
        digest = hashlib.sha256()
        for key in sorted(batch):
            tensor = batch[key]
            digest.update(key.encode())
            digest.update(str(tuple(tensor.shape)).encode())
            digest.update(str(tensor.dtype).encode())
            digest.update(tensor.contiguous().numpy().tobytes())
        digests.append(digest.hexdigest())
    return digests


def patch_eos(monkeypatch, tokenizer):
    # ``launch`` resolves the eos ids through the same helper the trainer script uses; pin it to the tiny tokenizer.
    monkeypatch.setattr(group_rows, "resolve_eos_token_ids", lambda *a, **k: frozenset({tokenizer.eos_token_id}))


def test_a_second_launch_runs_no_map_pass_and_collates_the_same_batches(monkeypatch, cache):
    render_tokenizer, token_tokenizer = TemplateTokenizer(), make_offline_tokenizer()
    patch_eos(monkeypatch, token_tokenizer)

    first_train, first_eval = launch(cache, render_tokenizer, token_tokenizer)
    fresh_train, fresh_eval = fresh_map(cache, render_tokenizer, token_tokenizer)
    pad = token_tokenizer.pad_token_id
    assert len(first_train) == 2 * GROUPS

    # The second launch: any ``Dataset.map`` (the four passes of a launch) fails the test.
    def no_map(self, *args, **kwargs):
        pytest.fail("a map pass ran on the second launch")

    monkeypatch.setattr(Dataset, "map", no_map)
    second_train, second_eval = launch(cache, render_tokenizer, token_tokenizer)
    monkeypatch.undo()

    for label, read_back, first, fresh in (
        ("train", second_train, first_train, fresh_train),
        ("eval", second_eval, first_eval, fresh_eval),
    ):
        assert read_back.data.table.equals(first.data.table), f"{label} rows moved on the read-back path"
        assert read_back.data.table.equals(fresh.data.table), f"{label} rows differ from a fresh map"
        digests = batch_digests(read_back, pad)
        assert digests == batch_digests(fresh, pad), f"{label} batch digests differ from a fresh map"
        assert digests == batch_digests(first, pad)
        assert len(digests) == -(-len(read_back) // MICRO_BATCH) > 1


def test_digests_are_tensor_exact_not_only_table_equal(monkeypatch, cache):
    """The digest helper itself moves when one token does, so the equality above is not vacuous."""
    token_tokenizer = make_offline_tokenizer()
    patch_eos(monkeypatch, token_tokenizer)
    train, _ = launch(cache, TemplateTokenizer(), token_tokenizer)
    pad = token_tokenizer.pad_token_id
    rows = train.to_list()
    rows[0]["completion_input_ids"] = [*rows[0]["completion_input_ids"][:-1], 99]
    assert batch_digests(Dataset.from_list(rows), pad) != batch_digests(train, pad)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
