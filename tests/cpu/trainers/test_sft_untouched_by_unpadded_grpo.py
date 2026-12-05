"""The unpadded offline GRPO step (``HALO_UNPADDED_GRPO``) adds no module, call or default to the SFT step.

Static: the SFT entry point's import closure holds no file the step changed. Dynamic: a real ``training_step`` of the SFT
trainer on a tiny Nemotron-H calls no function of those files, with the switch off and with it unset."""

import subprocess
import sys
from pathlib import Path

import pytest
import torch
from accelerate import Accelerator
from datasets import Dataset
from trl import SFTConfig

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.offline_grpo import make_offline_tokenizer
from tests.common.parallelism import make_parallelism_config
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

ROOT = Path(__file__).resolve().parents[3]
# Every file the unpadded step adds or edits outside tests and notes.
CHANGED = (
    "halo/trainers/grpo/logprob_scoring.py",
    "halo/trainers/grpo/offline/checkpointing_plan.py",
    "halo/trainers/grpo/offline/trainer.py",
    "halo/trainers/grpo/offline/unpadded_rows.py",
    "scripts/training/grpo/offline.py",
)
SEQ_LEN, PROMPT_LEN = 24, 8

_CLOSURE = """
import importlib, sys
for name in sys.argv[1:]:
    importlib.import_module(name)
for module in list(sys.modules.values()):
    path = getattr(module, "__file__", None)
    if path:
        print(path)
"""


@pytest.mark.parametrize("entry", ["halo.trainers.sft", "scripts.training.sft"])
def test_the_sft_import_closure_holds_no_file_the_unpadded_step_changed(entry):
    result = subprocess.run(
        [sys.executable, "-c", _CLOSURE, entry],
        cwd=ROOT,
        env={"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin", "HOME": str(Path.home())},
        capture_output=True,
        text=True,
        check=True,
    )
    loaded = {Path(line).resolve() for line in result.stdout.splitlines() if line}
    assert not [name for name in CHANGED if (ROOT / name).resolve() in loaded]
    assert not [path for path in loaded if "halo/trainers/grpo" in path.as_posix()], "no GRPO trainer module"


def _trainer(tmp_path) -> DistributedSFTTrainer:
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["nemotron_h"])
    args = SFTConfig(
        output_dir=str(tmp_path),
        use_cpu=True,
        bf16=False,
        max_length=SEQ_LEN,
        per_device_train_batch_size=1,
        gradient_checkpointing=False,
        use_liger_kernel=False,
        remove_unused_columns=False,
        dataloader_num_workers=0,
        eval_strategy="no",
        save_strategy="no",
        report_to="none",
    )
    return DistributedSFTTrainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_dict({"input_ids": [list(range(3, 3 + SEQ_LEN))] * 2}),
        processing_class=make_offline_tokenizer(),
        parallelism_config=make_parallelism_config(world_size=1, gpus_per_node=1),
    )


def _called_files(trainer) -> set[str]:
    """The repo files with a function called by one ``training_step``."""
    generator = torch.Generator().manual_seed(1)
    input_ids = torch.randint(0, trainer.model.config.vocab_size, (1, SEQ_LEN), generator=generator)
    labels = input_ids.clone()
    labels[:, :PROMPT_LEN] = LABEL_IGNORE_INDEX
    row = {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids), "labels": labels}
    count = torch.tensor(int((labels[:, 1:] != LABEL_IGNORE_INDEX).sum()))
    seen: set[str] = set()
    root = str(ROOT)

    def profile(frame, event, _arg):
        if event == "call" and frame.f_code.co_filename.startswith(root):
            seen.add(Path(frame.f_code.co_filename).resolve().relative_to(ROOT).as_posix())

    trainer.current_gradient_accumulation_steps = 1
    sys.setprofile(profile)
    try:
        trainer.training_step(trainer.model, row, count)
    finally:
        sys.setprofile(None)
    return seen


@pytest.mark.parametrize("switch", [None, "0", "1"])
def test_an_sft_step_calls_nothing_the_unpadded_step_changed(tmp_path, switch, monkeypatch):
    monkeypatch.setattr(Accelerator, "num_processes", property(lambda self: 1))
    if switch is None:
        monkeypatch.delenv("HALO_UNPADDED_GRPO", raising=False)
    else:
        monkeypatch.setenv("HALO_UNPADDED_GRPO", switch)
    called = _called_files(_trainer(tmp_path))
    assert "halo/trainers/sft.py" in called or any("trainers/sft" in name for name in called)
    assert not called & set(CHANGED)
    assert not [name for name in called if "trainers/grpo" in name]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
