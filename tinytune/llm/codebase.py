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


GENERIC = frozenset((
    "forward", "setup", "main", "init", "reset", "update", "build", "apply",
    "config", "name", "size", "shape", "dtype", "device", "data", "args",
    "kwargs", "self", "cls", "value", "values", "keys", "items", "result",
    "output", "outputs", "input", "inputs", "index", "start", "end", "step",
    "state", "model", "module", "weight", "bias", "load", "save", "run",
    "test", "call", "func", "path", "file", "text", "type", "mode", "info"))


def project_identifiers(root, paths):
    """Names DeepInfer defines in ``paths``: functions, classes, methods,
    module-level names and ``self.<attr>`` targets; no keywords, builtins,
    dunders, names under 4 characters or ``GENERIC``."""
    import ast  # pylint: disable=import-outside-toplevel
    import builtins  # pylint: disable=import-outside-toplevel
    import keyword  # pylint: disable=import-outside-toplevel
    names = set()
    for path in paths:
        try:
            tree = ast.parse((Path(root) / path).read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                 ast.ClassDef)):
                names.add(node.name)
            elif isinstance(node, ast.Attribute) and isinstance(
                    node.ctx, ast.Store) and isinstance(
                        node.value, ast.Name) and node.value.id == "self":
                names.add(node.attr)
        for node in tree.body:
            targets = []
            if isinstance(node, ast.Assign):
                targets = node.targets
            elif isinstance(node, ast.AnnAssign):
                targets = [node.target]
            names.update(t.id for t in targets if isinstance(t, ast.Name))
    return {
        n for n in names
        if len(n) >= 4 and not n.startswith("__") and n not in GENERIC and
        not keyword.iskeyword(n) and not hasattr(builtins, n)
    }


def sample_identifiers(tokenizer, root, paths, names, *, n, seq, seed=0):
    """[(prompt ids, target ids, meta)] at project-identifier occurrences in
    ``paths`` (Python NAME tokens); ``meta["in_context"]``: the name already
    appears in the prompt text."""
    import io  # pylint: disable=import-outside-toplevel
    import tokenize  # pylint: disable=import-outside-toplevel
    candidates = []
    for path in paths:
        text = file_text(root, path)
        starts = [0]
        for line in text.splitlines(keepends=True):
            starts.append(starts[-1] + len(line))
        try:
            toks = list(tokenize.generate_tokens(io.StringIO(text).readline))
        except (tokenize.TokenError, SyntaxError, IndentationError):
            continue
        for tok in toks:
            if tok.type == tokenize.NAME and tok.string in names:
                row, col = tok.start
                candidates.append((path, starts[row - 1] + col, tok.string))
    rng = random.Random(seed)
    rng.shuffle(candidates)
    out, skipped, texts = [], 0, {}
    for path, start, name in candidates:
        if len(out) == n:
            break
        text = texts.setdefault(path, file_text(root, path))
        # BPE glues the preceding space / "." / "(" to the name: back off up
        # to two characters until the prompt tokens are a clean prefix.
        for back in (0, 1, 2):
            cut = start - back
            if cut < 0:
                break
            p_ids = tokenizer.encode(text[:cut])
            full = tokenizer.encode(text[:start + len(name)])
            if full[:len(p_ids)] == p_ids and len(full) > len(p_ids):
                break
        else:
            skipped += 1
            continue
        if full[:len(p_ids)] != p_ids or len(full) == len(p_ids):
            skipped += 1
            continue
        target = full[len(p_ids):][:TARGET_MAX]
        prompt = p_ids[-(seq - len(target)):]
        seen = name in tokenizer.decode(prompt)
        out.append((prompt, target, {"path": path, "name": name,
                                     "in_context": seen}))
    return out, skipped


def exact_targets(model, tokenizer, samples, *, seq, batch=4):
    """Per sample: (all target tokens argmax-correct, correct tokens,
    target tokens, first-token prediction text)."""
    pad = tokenizer.eos_token_id
    out = []
    for i in range(0, len(samples), batch):
        chunk = samples[i:i + batch]
        b = len(chunk)
        inputs = np.full((b, seq), pad, dtype=np.int32)
        pos = np.zeros((b, TARGET_MAX), dtype=np.int32)
        for r, (prompt, target, _) in enumerate(chunk):
            ids = prompt + target
            inputs[r, :len(ids)] = ids
            pos[r, :len(target)] = np.arange(len(prompt) - 1,
                                             len(prompt) - 1 + len(target))
        hidden = model.model(mx.array(inputs))
        g = mx.take_along_axis(
            hidden,
            mx.broadcast_to(mx.array(pos)[..., None],
                            (b, TARGET_MAX, hidden.shape[-1])), 1)
        pred = mx.argmax(lm_logits(model, g), -1)
        mx.eval(pred)
        pred = np.array(pred)
        for r, (_, target, _) in enumerate(chunk):
            m = len(target)
            ok = pred[r, :m] == np.array(target)
            out.append((bool(ok.all()), int(ok.sum()), m,
                        tokenizer.decode(pred[r, :m].tolist())))
    return out


def evaluate_identifiers(model, tokenizer, root, train_paths, test_paths, *,
                         seq, n=1000, seed=0):
    """Project-identifier exact match on held-out files, overall and for
    names not in the prompt."""
    names = project_identifiers(root, train_paths)
    samples, skipped = sample_identifiers(tokenizer, root, test_paths, names,
                                          n=n, seq=seq, seed=seed)
    scored = exact_targets(model, tokenizer, samples, seq=seq)
    records = [{**meta, "exact": ok, "pred": pred}
               for (_, _, meta), (ok, _, _, pred) in zip(samples, scored)]
    fresh = [r for r in records if not r["in_context"]]
    return {
        "project_names": len(names),
        "samples": len(records),
        "skipped": skipped,
        "exact": sum(r["exact"] for r in records),
        "exact_rate": sum(r["exact"] for r in records) / max(len(records), 1),
        "fresh": len(fresh),
        "fresh_exact": sum(r["exact"] for r in fresh),
        "fresh_rate": sum(r["exact"] for r in fresh) / max(len(fresh), 1),
        "records": records,
    }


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
