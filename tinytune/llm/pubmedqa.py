"""PubMedQA (pqa_labeled) as a LoRA task: stand-in for records that stay local.

Split: the 1000 expert-labeled questions, stratified by answer and shuffled
with ``seed``, 500 train / 500 test.

Prompt: ``Context:\\n<abstract sections>\\n\\nQuestion: <q>\\nAnswer (yes, no,
or maybe):``. Target: `` <decision>. <long answer><eos>``, at most
``TARGET_MAX`` tokens; the context is cut from its start when prompt + target
exceed ``seq``. The loss is the mean token cross-entropy over the target.

Accuracy: one forward of the prompt; the prediction is the argmax of the
next-token logits over the three answer tokens (`` yes`` / `` no`` /
`` maybe``). Reported with macro-F1 over the three classes.
"""
import random

import mlx.core as mx
from mlx import nn
import numpy as np
from datasets import load_from_disk

from tinytune.llm.model import lm_logits

LABELS = ("yes", "no", "maybe")
TARGET_MAX = 96


def split(path, seed=0, n_train=500):
    """(train, test) lists of examples, stratified by ``final_decision``."""
    data = list(load_from_disk(str(path))["train"])
    rng = random.Random(seed)
    train, test = [], []
    for label in LABELS:
        group = [e for e in data if e["final_decision"] == label]
        rng.shuffle(group)
        k = round(len(group) * n_train / len(data))
        train += group[:k]
        test += group[k:]
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


def prompt_text(example):
    context = "\n".join(example["context"]["contexts"])
    return (f"Context:\n{context}\n\nQuestion: {example['question']}\n"
            "Answer (yes, no, or maybe):")


def encode(tokenizer, example, seq):
    """(prompt ids, target ids) with the prompt cut to fit ``seq``."""
    target = tokenizer.encode(
        f" {example['final_decision']}. {example['long_answer']}")
    target = target[:TARGET_MAX - 1] + [tokenizer.eos_token_id]
    prompt = tokenizer.encode(prompt_text(example))
    head = tokenizer.encode("Context:\n")
    room = seq - len(target)
    if len(prompt) > room:
        prompt = head + prompt[len(prompt) - (room - len(head)):]
    return prompt, target


def answer_ids(tokenizer):
    ids = [tokenizer.encode(" " + label) for label in LABELS]
    assert all(len(i) == 1 for i in ids), ids
    return [i[0] for i in ids]


class Batches:
    """Training batches: epochs reshuffled with ``seed``; batch ``k`` is a
    pure function of ``k`` (resumable)."""

    def __init__(self, tokenizer, examples, *, batch, seq, seed=0):
        self.encoded = [encode(tokenizer, e, seq) for e in examples]
        self.batch, self.seq, self.seed = batch, seq, seed
        self.pad = tokenizer.eos_token_id

    def order(self, epoch):
        idx = list(range(len(self.encoded)))
        random.Random(self.seed * 1000 + epoch).shuffle(idx)
        return idx

    def __call__(self, k):
        per_epoch = len(self.encoded) // self.batch
        epoch, j = divmod(k, per_epoch)
        idx = self.order(epoch)[j * self.batch:(j + 1) * self.batch]
        return self.make([self.encoded[i] for i in idx])

    def make(self, pairs):
        """inputs [B, seq], gather positions / targets / mask [B, TARGET_MAX]."""
        b = len(pairs)
        inputs = np.full((b, self.seq), self.pad, dtype=np.int32)
        pos = np.zeros((b, TARGET_MAX), dtype=np.int32)
        tgt = np.zeros((b, TARGET_MAX), dtype=np.int32)
        mask = np.zeros((b, TARGET_MAX), dtype=np.float32)
        for r, (prompt, target) in enumerate(pairs):
            ids = prompt + target
            inputs[r, :len(ids)] = ids
            n = len(target)
            pos[r, :n] = np.arange(len(prompt) - 1, len(prompt) - 1 + n)
            tgt[r, :n] = target
            mask[r, :n] = 1
        return tuple(mx.array(a) for a in (inputs, pos, tgt, mask))


def loss_fn(model, inputs, pos, tgt, mask):
    """Mean cross-entropy over the target tokens."""
    hidden = model.model(inputs)
    b, a = pos.shape
    gathered = mx.take_along_axis(
        hidden, mx.broadcast_to(pos[..., None], (b, a, hidden.shape[-1])), 1)
    logits = lm_logits(model, gathered).astype(mx.float32)
    ce = nn.losses.cross_entropy(logits, tgt, reduction="none")
    return (ce * mask).sum() / mask.sum()


CHAT_SYSTEM = ("You are a biomedical expert. Read the abstract and answer "
               "the research question with exactly one word: yes, no, or "
               "maybe.")


def chat_prompt_ids(tokenizer, example, seq):
    """Chat-template prompt (thinking off) ending where the answer starts."""
    context = "\n".join(example["context"]["contexts"])
    messages = [{"role": "system", "content": CHAT_SYSTEM}, {
        "role": "user",
        "content": f"Abstract:\n{context}\n\nQuestion: {example['question']}"
    }]
    text = tokenizer.apply_chat_template(messages,
                                         add_generation_prompt=True,
                                         enable_thinking=False,
                                         tokenize=False)
    ids = tokenizer.encode(text)
    return ids[-seq:]


def chat_answer_ids(tokenizer):
    """Per label, the single-token spellings counted for it."""
    out = []
    for label in LABELS:
        variants = [tokenizer.encode(v) for v in (label, label.capitalize())]
        assert all(len(v) == 1 for v in variants), variants
        out.append([v[0] for v in variants])
    return out


def evaluate_chat(model, tokenizer, examples, *, seq, batch=4):
    """Base-model baseline through the chat template: the label whose
    spellings (``yes`` / ``Yes``...) carry the most probability mass at the
    first answer token."""
    groups = chat_answer_ids(tokenizer)
    pad = tokenizer.eos_token_id
    preds = []
    for i in range(0, len(examples), batch):
        chunk = [chat_prompt_ids(tokenizer, e, seq)
                 for e in examples[i:i + batch]]
        width = max(len(c) for c in chunk)
        inputs = np.full((len(chunk), width), pad, dtype=np.int32)
        last = np.zeros((len(chunk),), dtype=np.int32)
        for r, ids in enumerate(chunk):
            inputs[r, :len(ids)] = ids
            last[r] = len(ids) - 1
        hidden = model.model(mx.array(inputs))
        h = hidden[mx.arange(len(chunk)), mx.array(last)]
        logp = nn.log_softmax(lm_logits(model, h).astype(mx.float32), -1)
        scores = mx.stack(
            [mx.logsumexp(logp[:, mx.array(g)], axis=-1) for g in groups], -1)
        choice = mx.argmax(scores, -1)
        mx.eval(choice)
        preds += [LABELS[int(c)] for c in choice.tolist()]
    return _scores(examples, preds, losses=None)


def _scores(examples, preds, losses):
    gold = [e["final_decision"] for e in examples]
    f1s = []
    for label in LABELS:
        tp = sum(p == g == label for p, g in zip(preds, gold))
        fp = sum(p == label != g for p, g in zip(preds, gold))
        fn = sum(g == label != p for p, g in zip(preds, gold))
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    correct = sum(p == g for p, g in zip(preds, gold))
    return {
        "n": len(gold),
        "correct": correct,
        "accuracy": correct / len(gold),
        "macro_f1": sum(f1s) / len(f1s),
        "f1": dict(zip(LABELS, f1s)),
        "target_loss": float(np.mean(losses)) if losses else None,
        "preds": preds,
        "pubids": [e["pubid"] for e in examples],
    }


def evaluate(model, tokenizer, examples, *, seq, batch=4):
    """Accuracy, macro-F1, test target loss and per-example predictions."""
    ids = mx.array(answer_ids(tokenizer))
    pairs = [encode(tokenizer, e, seq) for e in examples]
    batches = Batches(tokenizer, [], batch=batch, seq=seq)
    preds, losses = [], []
    for i in range(0, len(pairs), batch):
        chunk = pairs[i:i + batch]
        inputs, pos, tgt, mask = batches.make(chunk)
        hidden = model.model(inputs)
        b, a = pos.shape
        gathered = mx.take_along_axis(
            hidden, mx.broadcast_to(pos[..., None], (b, a, hidden.shape[-1])),
            1)
        logits = lm_logits(model, gathered).astype(mx.float32)
        ce = nn.losses.cross_entropy(logits, tgt, reduction="none")
        per = (ce * mask).sum(1) / mask.sum(1)
        choice = mx.argmax(logits[:, 0][:, ids], axis=-1)
        mx.eval(per, choice)
        preds += [LABELS[int(c)] for c in choice.tolist()]
        losses += per.tolist()
    gold = [e["final_decision"] for e in examples]
    acc = sum(p == g for p, g in zip(preds, gold)) / len(gold)
    f1s = []
    for label in LABELS:
        tp = sum(p == g == label for p, g in zip(preds, gold))
        fp = sum(p == label != g for p, g in zip(preds, gold))
        fn = sum(g == label != p for p, g in zip(preds, gold))
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return {
        "n": len(gold),
        "correct": sum(p == g for p, g in zip(preds, gold)),
        "accuracy": acc,
        "macro_f1": sum(f1s) / len(f1s),
        "f1": dict(zip(LABELS, f1s)),
        "target_loss": float(np.mean(losses)),
        "preds": preds,
        "pubids": [e["pubid"] for e in examples],
    }
