"""A code repository as a LoRA task: stand-in for a company's private code.

The repository (DeepInfer, created 2026-10, after the model) is split by file
with ``seed``: ``test_frac`` of the ``.py`` files are held out entirely.

Training: every train file as ``# file: <path>\\n<source>``, joined with the
EOS token, tokenized once and cut into ``seq``-token windows; plain causal LM
loss over every position (``pubmedqa.loss_fn`` with all positions gathered).

Evaluation on the held-out files:

* ``ppl``: mean token cross-entropy over all ``seq`` windows of the test text
  (and its exp).
* ``line exact match``: ``n_lines`` code lines sampled with ``seed`` (not
  blank, not a comment, 10-160 characters after the indentation). Context:
  the file header and source before the line, including its indentation, cut
  from the left to fit. The line is an exact match when the argmax at every
  target position equals the true token: then greedy decoding writes the
  line exactly, so this equals a greedy-generation check with one forward.
  Lines whose tokenization does not split cleanly at the indentation are
  skipped (counted). Token accuracy over the same targets is reported too.
"""
import random
from pathlib import Path

import mlx.core as mx
from mlx import nn
import numpy as np

from tinytune.llm.model import lm_logits

TARGET_MAX = 96


def files(root):
    root = Path(root)
    return sorted(
        str(p.relative_to(root)) for p in root.rglob("*.py")
        if ".git" not in p.parts)


def split(root, seed=0, test_frac=0.1):
    """(train paths, test paths) by file."""
    paths = files(root)
    rng = random.Random(seed)
    rng.shuffle(paths)
    k = max(1, round(len(paths) * test_frac))
    return sorted(paths[k:]), sorted(paths[:k])


def file_text(root, path):
    source = (Path(root) / path).read_text(encoding="utf-8", errors="replace")
    return f"# file: {path}\n{source}"


def windows(tokenizer, root, paths, seq):
    """[N, seq] int32 windows of the joined, tokenized files."""
    ids = []
    for path in paths:
        ids += tokenizer.encode(file_text(root, path)) + [tokenizer.eos_token_id]
    n = len(ids) // seq
    return np.array(ids[:n * seq], dtype=np.int32).reshape(n, seq)


def _full_targets(win):
    """inputs / pos / tgt / mask predicting every next token of windows."""
    b, seq = win.shape
    pos = np.broadcast_to(np.arange(seq - 1, dtype=np.int32), (b, seq - 1))
    return (mx.array(win), mx.array(pos), mx.array(win[:, 1:]),
            mx.ones((b, seq - 1), dtype=mx.float32))


class Batches:
    """Training batches over shuffled windows; batch ``k`` is a pure function
    of ``k`` (resumable)."""

    def __init__(self, tokenizer, root, paths, *, batch, seq, seed=0):
        self.win = windows(tokenizer, root, paths, seq)
        self.batch, self.seed = batch, seed

    def __call__(self, k):
        per_epoch = len(self.win) // self.batch
        epoch, j = divmod(k, per_epoch)
        idx = list(range(len(self.win)))
        random.Random(self.seed * 1000 + epoch).shuffle(idx)
        pick = idx[j * self.batch:(j + 1) * self.batch]
        return _full_targets(self.win[pick])


def sample_lines(tokenizer, root, paths, *, n, seq, seed=0):
    """[(prompt ids, target ids, meta)] for the line exact-match test."""
    candidates = []
    for path in paths:
        text = file_text(root, path)
        offset = 0
        for line in text.splitlines(keepends=True):
            body = line.strip()
            if (10 <= len(body) <= 160 and not body.startswith("#") and
                    not line.startswith("# file:")):
                indent = len(line) - len(line.lstrip())
                # BPE glues the last indentation space to the first word
                # (" return"): cut one space earlier on indented lines.
                cut = indent - 1 if indent and line[indent - 1] == " " else indent
                candidates.append((path, offset + cut, line[cut:].rstrip("\n")))
            offset += len(line)
    rng = random.Random(seed)
    rng.shuffle(candidates)
    out, skipped = [], 0
    texts = {}
    for path, start, body in candidates:
        if len(out) == n:
            break
        text = texts.setdefault(path, file_text(root, path))
        prefix = text[:start]
        p_ids = tokenizer.encode(prefix)
        full = tokenizer.encode(prefix + body)
        if full[:len(p_ids)] != p_ids or len(full) == len(p_ids):
            skipped += 1
            continue
        target = full[len(p_ids):][:TARGET_MAX]
        prompt = p_ids[-(seq - len(target)):]
        out.append((prompt, target, {"path": path, "line": body}))
    return out, skipped


def evaluate(model, tokenizer, root, paths, *, seq, n_lines=500, batch=4,
             seed=0):
    """Test perplexity and next-line exact match on held-out files."""
    win = windows(tokenizer, root, paths, seq)
    ce_sum, ce_n = 0.0, 0
    for i in range(0, len(win), batch):
        inputs, pos, tgt, mask = _full_targets(win[i:i + batch])
        hidden = model.model(inputs)
        logits = lm_logits(model, hidden[:, :-1]).astype(mx.float32)
        ce = nn.losses.cross_entropy(logits, tgt, reduction="sum")
        mx.eval(ce)
        ce_sum += float(ce)
        ce_n += int(mask.sum())
    lines, skipped = sample_lines(tokenizer, root, paths, n=n_lines, seq=seq,
                                  seed=seed)
    pad = tokenizer.eos_token_id
    exact, tok_ok, tok_n, records = 0, 0, 0, []
    for i in range(0, len(lines), batch):
        chunk = lines[i:i + batch]
        b = len(chunk)
        inputs = np.full((b, seq), pad, dtype=np.int32)
        pos = np.zeros((b, TARGET_MAX), dtype=np.int32)
        tgt = np.zeros((b, TARGET_MAX), dtype=np.int32)
        mask = np.zeros((b, TARGET_MAX), dtype=np.float32)
        for r, (prompt, target, _) in enumerate(chunk):
            ids = prompt + target
            inputs[r, :len(ids)] = ids
            m = len(target)
            pos[r, :m] = np.arange(len(prompt) - 1, len(prompt) - 1 + m)
            tgt[r, :m] = target
            mask[r, :m] = 1
        hidden = model.model(mx.array(inputs))
        g = mx.take_along_axis(
            hidden,
            mx.broadcast_to(mx.array(pos)[..., None],
                            (b, TARGET_MAX, hidden.shape[-1])), 1)
        pred = mx.argmax(lm_logits(model, g), -1)
        mx.eval(pred)
        pred = np.array(pred)
        for r, (_, target, meta) in enumerate(chunk):
            m = len(target)
            ok = pred[r, :m] == np.array(target)
            exact += bool(ok.all())
            tok_ok += int(ok.sum())
            tok_n += m
            records.append({
                **meta, "line": meta["line"].strip(), "exact": bool(ok.all()),
                "pred": tokenizer.decode(pred[r, :m].tolist())
            })
    mean_ce = ce_sum / max(ce_n, 1)
    return {
        "test_files": len(paths),
        "test_tokens": ce_n,
        "test_ce": mean_ce,
        "test_ppl": float(np.exp(mean_ce)),
        "lines": len(lines),
        "lines_skipped": skipped,
        "exact": exact,
        "exact_match": exact / max(len(lines), 1),
        "token_acc": tok_ok / max(tok_n, 1),
        "records": records,
    }
