#!/usr/bin/env python
"""The aligned head loss (``halo/model_loading/liger/aligned_head.py``): the head GEMMs run over a vocabulary padded to
64 rows while the loss, the token accuracy and the gradient reaching the hidden states stay the cut's. Liger's
Triton kernel is CUDA-only, so a torch stand-in written from its source (reads ``n_cols`` columns of rows ``X_stride``
apart, caps in fp32, writes the logit gradient in place) runs the loop; one test runs the real kernel in Triton's
interpreter, in a process of its own, as the interpreter is chosen at import."""

import os
import subprocess
import sys
import types

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.loss.loss_utils import ForCausalLMLoss
from transformers.models.inkling2 import Inkling2ForCausalLM
from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig

from halo.model_loading.liger import aligned_head, cross_entropy
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.inkling2 import TINY_INKLING2_TEXT

VOCAB, STORED, WIDTH, TOKENS = 45, 70, 8, 22
CAP = 2.0


class _TorchKernel:
    """``liger_cross_entropy_kernel[(rows,)](...)`` for a hard label, no weight, label smoothing or z-loss."""

    def __init__(self):
        self.n_cols = []
        self.planes = []

    def __getitem__(self, grid):
        return lambda **kw: self._run(grid[0], **kw)

    def _run(self, rows, *, X_ptr, X_stride, Y_ptr, loss_ptr, token_accuracy_ptr, n_cols, n_non_ignore, ignore_index,
             reduction, softcap, **_):  # fmt: skip
        targets = Y_ptr.tolist()  # the kernel's own load of the labels, not a read by the loop under test
        self.n_cols.append(n_cols)
        self.planes.append(tuple(X_ptr.shape))
        for row in range(rows):
            x = X_ptr.as_strided((n_cols,), (1,), row * X_stride).float()  # a view, as the kernel's pointer is
            y = targets[row]
            if y == ignore_index:
                X_ptr.as_strided((n_cols,), (1,), row * X_stride).zero_()
                continue
            raw = x.clone()
            cap = raw if softcap is None else softcap * torch.tanh(raw / softcap)
            lse = torch.logsumexp(cap, 0)
            grad = torch.exp(cap - lse)
            grad[y] -= 1
            if softcap is not None:
                grad = grad * (1 - (cap / softcap) ** 2)
            scale = 1 / n_non_ignore if reduction == "mean" else 1
            loss_ptr[row] = (lse - cap[y]) * scale
            token_accuracy_ptr[row] = float(cap.argmax() == y)
            X_ptr.as_strided((n_cols,), (1,), row * X_stride).copy_((grad * scale).to(X_ptr.dtype))


@pytest.fixture
def kernel(monkeypatch):
    stand_in = _TorchKernel()
    monkeypatch.setattr(aligned_head, "liger_cross_entropy_kernel", stand_in)
    monkeypatch.setattr(aligned_head, "CHUNK_ROWS", 4)  # the 22 test tokens in 6 chunks
    return stand_in


def _head(rows=STORED):
    """A frozen head that stores junk rows past the cut, as the release's padded table does."""
    torch.manual_seed(0)
    head = nn.Linear(WIDTH, rows, bias=False)
    head.weight.requires_grad_(False)
    return head


def _batch():
    generator = torch.Generator().manual_seed(1)
    hidden = torch.randn(1, TOKENS, WIDTH, generator=generator)
    labels = torch.randint(0, VOCAB, (1, TOKENS), generator=generator)
    labels[0, :3] = -100  # the masked ignore index
    labels[0, 3:6] = torch.tensor([VOCAB - 1, VOCAB - 2, VOCAB - 6])  # the last real columns
    return hidden, labels


def _reference(hidden, head, labels, softcap, items=None):
    """The unpadded cross entropy over the cut rows, fp32 autograd."""
    hidden = hidden.clone().requires_grad_()
    logits = hidden @ head.weight[:VOCAB].T
    if softcap is not None:
        logits = softcap * torch.tanh(logits / softcap)
    loss = ForCausalLMLoss(logits, labels, vocab_size=VOCAB, num_items_in_batch=items)
    loss.backward()
    return loss.detach(), hidden.grad


@pytest.mark.parametrize("items", [None, 17])
@pytest.mark.parametrize("softcap", [None, CAP])
def test_padded_loss_and_hidden_gradient_equal_the_cut_heads(kernel, softcap, items):
    head = _head()
    hidden, labels = _batch()
    expected_loss, expected_grad = _reference(hidden, head, labels, softcap, items)
    hidden = hidden.clone().requires_grad_()
    loss, _, accuracy, _ = aligned_head.aligned_head_loss(
        hidden, head, VOCAB, labels, None, final_logit_softcapping=softcap, num_items_in_batch=items
    )
    loss.backward()
    torch.testing.assert_close(loss, expected_loss)
    torch.testing.assert_close(hidden.grad, expected_grad)
    assert set(kernel.n_cols) == {VOCAB}, "the kernel saw the padded width"
    assert len(kernel.n_cols) > 1, "the premise: the rows were chunked"
    shifted = F.pad(labels, (0, 1), value=-100)[..., 1:]
    with torch.no_grad():
        picked = (hidden @ head.weight[:VOCAB].T).argmax(-1)
    assert accuracy == ((picked == shifted) & (shifted != -100)).sum() / (shifted != -100).sum()


@pytest.mark.parametrize("items, host_reads", [(17, 0), (None, 1)])
def test_a_sum_keeps_the_count_on_the_device_and_a_mean_reads_it_once(kernel, monkeypatch, items, host_reads):
    """The kernel reads the unmasked-token count only to normalise a mean, so under ``num_items_in_batch`` (a sum) the
    loop makes no host read of it (``int``, ``item``, ``bool``, ``index`` on a tensor); a mean reads it once."""
    head = _head()
    hidden, labels = _batch()
    reads = []

    def counting(original):
        return lambda self, *a, **k: reads.append(1) or original(self, *a, **k)

    with monkeypatch.context() as patch:
        for name in ("item", "__int__", "__bool__", "__index__"):
            patch.setattr(torch.Tensor, name, counting(getattr(torch.Tensor, name)))
        aligned_head.aligned_head_loss(hidden, head, VOCAB, labels, None, num_items_in_batch=items)
    assert len(reads) == host_reads


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_the_chunk_rows_move_neither_the_loss_nor_the_gradient(kernel, monkeypatch, dtype):
    """1,024 rows a chunk against 256: 2,500 tokens are 3 chunks or 10, the same loss and gradient to ``assert_close``'s
    default tolerance (the CPU's GEMM rows do not depend on the chunk, so 0 elements differ here; a GPU may move ulps)."""
    generator = torch.Generator().manual_seed(2)
    head = _head().to(dtype)
    hidden = torch.randn(2500, WIDTH, generator=generator).to(dtype)
    labels = torch.randint(0, VOCAB, (2500,), generator=generator)
    labels[::7] = -100
    results = {}
    for rows in (256, 1024):
        monkeypatch.setattr(aligned_head, "CHUNK_ROWS", rows)
        kernel.planes.clear()
        h = hidden.clone().requires_grad_()
        loss, _, accuracy, _ = aligned_head.aligned_head_loss(h, head, VOCAB, None, labels, num_items_in_batch=1700)
        loss.backward()
        results[rows] = (loss.detach(), h.grad, accuracy, len(kernel.planes), max(p[0] for p in kernel.planes))
    (loss_a, grad_a, acc_a, calls_a, rows_a), (loss_b, grad_b, acc_b, calls_b, rows_b) = results.values()
    assert (calls_a, rows_a, calls_b, rows_b) == (10, 256, 3, 1024), "the premise: 10 chunks, then 3"
    torch.testing.assert_close(loss_a, loss_b)
    torch.testing.assert_close(grad_a, grad_b)
    assert acc_a == acc_b


def test_the_padded_weight_is_zero_past_the_cut_and_cached_until_the_weight_moves():
    head = _head()
    padded = aligned_head.padded_head_weight(head, VOCAB)
    assert padded.shape == (64, WIDTH) and torch.equal(padded[:VOCAB], head.weight[:VOCAB])
    assert not padded[VOCAB:].any(), "stored rows past the cut must not enter the GEMMs"
    assert aligned_head.padded_head_weight(head, VOCAB) is padded
    with torch.no_grad():
        head.weight.add_(1)
    refreshed = aligned_head.padded_head_weight(head, VOCAB)
    assert refreshed is not padded and torch.equal(refreshed[:VOCAB], head.weight[:VOCAB])


def test_a_trainable_head_or_an_unsupported_option_keeps_ligers_loop():
    head = _head()
    hidden = torch.zeros(2, WIDTH, device="meta")  # is_cuda is False on any CPU tensor; mimic the CUDA verdict
    cuda = types.SimpleNamespace(is_cuda=True, dtype=head.weight.dtype)
    assert aligned_head.supports_aligned_head(cuda, head, VOCAB, {})
    assert not aligned_head.supports_aligned_head(hidden, head, VOCAB, {}), "a CPU plane never takes the Triton loop"
    assert not aligned_head.supports_aligned_head(cuda, head, 64, {}), "an aligned cut gains nothing"
    assert not aligned_head.supports_aligned_head(cuda, head, VOCAB, {"use_token_scaling": True})
    head.weight.requires_grad_(True)
    assert not aligned_head.supports_aligned_head(cuda, head, VOCAB, {}), "a trained head needs dW"


def test_the_fused_loss_of_inkling2_takes_the_aligned_loop(kernel, monkeypatch):
    """Wired through ``_fused_causal_lm_loss``: the head's 500 cut rows are padded to 512, the loss and the gradient
    reaching the backbone are the stock head's."""
    apply_inkling2_patches()
    torch.manual_seed(0)
    config = Inkling2TextConfig(**{**TINY_INKLING2_TEXT, "final_logit_softcapping": 0.02})
    model = Inkling2ForCausalLM(config).train()
    model.lm_head.weight.requires_grad_(False)
    model.forward = types.MethodType(cross_entropy.build_lce_forward(fp32_logits=True), model)
    monkeypatch.setattr(cross_entropy, "supports_aligned_head", lambda *a: aligned_head.aligned_rows(500) == 512)
    generator = torch.Generator().manual_seed(1)
    input_ids = torch.randint(0, 500, (2, 12), generator=generator)
    labels = input_ids.clone()
    labels[:, :3] = -100

    def grads(forward):
        model.zero_grad(set_to_none=True)
        loss = forward(input_ids=input_ids, labels=labels).loss
        loss.backward()
        return loss.detach(), {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

    native_loss, native = grads(lambda **kw: type(model).forward(model, **kw))
    aligned_loss, aligned = grads(model)
    assert kernel.n_cols and set(kernel.n_cols) == {500}
    torch.testing.assert_close(aligned_loss, native_loss)
    assert aligned.keys() == native.keys() and aligned
    for name, grad in aligned.items():
        torch.testing.assert_close(grad, native[name], msg=lambda m, name=name: f"{name}: {m}")


_INTERPRETED = """
import torch
from halo.model_loading.liger.aligned_head import _AlignedHeadCE, padded_head_weight
import torch.nn as nn
torch.manual_seed(0)
head = nn.Linear(8, 70, bias=False).requires_grad_(False)
hidden = torch.randn(22, 8, requires_grad=True)
targets = torch.randint(0, 45, (22,))
targets[:3] = -100
targets[3:6] = torch.tensor([44, 43, 39])
loss, accuracy = _AlignedHeadCE.apply(hidden, padded_head_weight(head, 45), targets, 45, None, -100, "sum")
loss.backward()
ref = hidden.detach().clone().requires_grad_()
expected = nn.functional.cross_entropy(ref @ head.weight[:45].T, targets, reduction="sum")
expected.backward()
torch.testing.assert_close(loss, expected)
torch.testing.assert_close(hidden.grad, ref.grad)
print("INTERPRETED OK")
"""


def test_the_real_kernel_reads_only_the_cut_columns_of_a_padded_plane():
    env = {
        **os.environ,
        "TRITON_INTERPRET": "1",
        "PYTHONPATH": os.getcwd() + os.pathsep + os.environ.get("PYTHONPATH", ""),
    }
    run = subprocess.run([sys.executable, "-c", _INTERPRETED], env=env, capture_output=True, text=True)
    assert "INTERPRETED OK" in run.stdout, run.stderr[-2000:]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
