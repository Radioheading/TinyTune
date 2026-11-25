"""Text-to-image quality of quantized inference arms against bf16 (#18).

Images come from ``examples/dreambooth/generate.py --prompts <file>`` (no
LoRA), one directory per arm: ``<root>/<arm>/p{prompt:02d}_s{seed}.png``.
Per image: CLIP-T, the cosine of the image and its own prompt (CLIP
ViT-B/16, as ``dreambooth_score.py``), and fidelity to the bf16 image of the
same prompt and seed: CLIP-I and DINO (dinov2-base CLS) cosines. The seed
distance s = 1 - cos(bf16 seed 0, bf16 seed 1) of the same prompt, averaged
over prompts, is the size of an equally good but different image.

Rule (#18 H24, fixed before any image was generated), arm X in
{w8a8, w8a8_keep}, 95% percentile bootstrap over prompts:
  CLIP-T  dT = X - bf16, paired:  lower > -0.005 not worse; upper < -0.005
          worse; otherwise undecided.
  fidelity gap = (w8 - X), paired, for CLIP-I and for DINO, margin 0.1 s of
          that metric: both uppers <= margin ok; either lower > margin worse;
          otherwise undecided.
  X "on par" = CLIP-T not worse and fidelity ok; "worse" = either worse;
  otherwise "undecided". keep30 recovers iff w8a8 is not on par and
  w8a8_keep is.

  python -m benchmark.infer_quality score --root DIR --prompts FILE \
      --out scores.json
  python -m benchmark.infer_quality stats --scores scores.json --out stats.json
"""
import argparse
import json
import os
import re

import numpy as np

REF, Q_ARM, CANDIDATES = 'bf16', 'w8', ('w8a8', 'w8a8_keep')
NAME = re.compile(r'p(\d+)_s(\d+)\.png$')
CLIP_T_MARGIN = 0.005
SEED_FRACTION = 0.1


def _images(arm_dir):
    """{(prompt, seed): path} of one arm directory."""
    out = {}
    for f in sorted(os.listdir(arm_dir)):
        m = NAME.match(f)
        if m:
            out[tuple(map(int, m.groups()))] = os.path.join(arm_dir, f)
    assert out, f'no p??_s?.png in {arm_dir}'
    return out


def score(root, prompts, device):
    """Per-image CLIP-T and fidelity to bf16 for every arm under root."""
    # Late import: torch / transformers are not needed for the statistics.
    from PIL import Image  # pylint: disable=import-outside-toplevel
    from benchmark.dreambooth_score import Scorer  # pylint: disable=import-outside-toplevel

    scorer = Scorer(device)
    texts = scorer.clip_text_embed(prompts)

    def embed(paths):
        ims = [Image.open(p).convert('RGB') for p in paths]
        return scorer.clip_image_embed(ims), scorer.dino_embed(ims)

    arms = sorted(
        d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    assert REF in arms, f'{REF} missing under {root}'
    keys = {arm: _images(os.path.join(root, arm)) for arm in arms}
    ref_keys = sorted(keys[REF])
    for arm in arms:
        assert sorted(keys[arm]) == ref_keys, f'{arm}: image set != {REF}'
    ref_clip, ref_dino = embed([keys[REF][k] for k in ref_keys])
    records = {}
    for arm in arms:
        clip, dino = embed([keys[arm][k] for k in ref_keys])
        records[arm] = [{
            'prompt': p,
            'seed': s,
            'clip_t': (texts[p] @ clip[i]).item(),
            'clip_i_ref': (ref_clip[i] @ clip[i]).item(),
            'dino_ref': (ref_dino[i] @ dino[i]).item(),
        } for i, (p, s) in enumerate(ref_keys)]
    index = {k: i for i, k in enumerate(ref_keys)}
    pairs = [{
        'prompt': p,
        'clip_i': (ref_clip[index[p, 0]] @ ref_clip[index[p, 1]]).item(),
        'dino': (ref_dino[index[p, 0]] @ ref_dino[index[p, 1]]).item(),
    } for p, s in ref_keys if s == 0 and (p, 1) in index]
    return {'root': root, 'records': records, 'bf16_seed_pairs': pairs}


def _per_prompt(records, field):
    """{prompt: mean of field over seeds}."""
    by = {}
    for r in records:
        by.setdefault(r['prompt'], []).append(r[field])
    return {p: float(np.mean(v)) for p, v in by.items()}


def paired(a, b, field, n_boot, rng):
    """Mean of a - b paired by (prompt, seed), CI by resampling prompts."""
    pa, pb = _per_prompt(a, field), _per_prompt(b, field)
    assert pa.keys() == pb.keys(), 'prompt sets differ'
    diff = np.array([pa[p] - pb[p] for p in sorted(pa)])
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot = diff[idx].mean(axis=1)
    return {
        'mean': float(diff.mean()),
        'lo': float(np.percentile(boot, 2.5)),
        'hi': float(np.percentile(boot, 97.5)),
        'prompts': len(diff),
        'images': len(a),
    }


def _clip_t_call(d):
    if d['lo'] > -CLIP_T_MARGIN:
        return 'not worse'
    if d['hi'] < -CLIP_T_MARGIN:
        return 'worse'
    return 'undecided'


def _fidelity_call(gaps, margins):
    if all(gaps[m]['hi'] <= margins[m] for m in margins):
        return 'ok'
    if any(gaps[m]['lo'] > margins[m] for m in margins):
        return 'worse'
    return 'undecided'


def verdict(clip_t, fidelity):
    """Combine the CLIP-T and fidelity calls into the arm's verdict."""
    if clip_t == 'not worse' and fidelity == 'ok':
        return 'on par'
    if 'worse' in (clip_t, fidelity):
        return 'worse'
    return 'undecided'


def stats(scores, n_boot=10000, seed=0):
    """Descriptive means, paired differences and the fixed verdicts."""
    rng = np.random.default_rng(seed)
    rec = scores['records']
    out = {'arms': {}, 'paired': {}, 'calls': {}}
    for arm, rs in rec.items():
        out['arms'][arm] = {
            f: float(np.mean([r[f] for r in rs]))
            for f in ('clip_t', 'clip_i_ref', 'dino_ref')
        }
        out['arms'][arm]['images'] = len(rs)
    for arm in rec:
        if arm == REF:
            continue
        out['paired'][arm] = {
            'clip_t_vs_bf16': paired(rec[arm], rec[REF], 'clip_t', n_boot, rng)
        }
        if Q_ARM in rec and arm != Q_ARM:
            for f in ('clip_t', 'clip_i_ref', 'dino_ref'):
                out['paired'][arm][f'{f}_w8_minus_arm'] = paired(
                    rec[Q_ARM], rec[arm], f, n_boot, rng)
    pairs = scores['bf16_seed_pairs']
    if not pairs or Q_ARM not in rec:
        out['calls'] = 'no verdict: needs seeds 0 and 1 and the w8 arm'
        return out
    seed_dist = {
        'clip_i_ref': 1 - float(np.mean([p['clip_i'] for p in pairs])),
        'dino_ref': 1 - float(np.mean([p['dino'] for p in pairs])),
    }
    margins = {m: SEED_FRACTION * d for m, d in seed_dist.items()}
    out['seed_distance'], out['margins'] = seed_dist, margins
    for arm in CANDIDATES:
        if arm not in rec:
            continue
        p = out['paired'][arm]
        t_call = _clip_t_call(p['clip_t_vs_bf16'])
        f_call = _fidelity_call({m: p[f'{m}_w8_minus_arm'] for m in margins},
                                margins)
        out['calls'][arm] = {
            'clip_t': t_call,
            'fidelity': f_call,
            'verdict': verdict(t_call, f_call)
        }
    out['calls'][Q_ARM] = {
        'clip_t': _clip_t_call(out['paired'][Q_ARM]['clip_t_vs_bf16'])
    }
    calls = out['calls']
    if all(a in calls for a in CANDIDATES):
        calls['keep30_recovers'] = (calls['w8a8']['verdict'] != 'on par' and
                                    calls['w8a8_keep']['verdict'] == 'on par')
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('score')
    s.add_argument('--root', required=True)
    s.add_argument('--prompts', required=True)
    s.add_argument('--device', default='cuda')
    s.add_argument(
        '--hf_home',
        default=os.path.expanduser('~/inkling_dm/work/DM2x3/fourtune/hfhome'))
    s.add_argument('--out', required=True)
    t = sub.add_parser('stats')
    t.add_argument('--scores', required=True)
    t.add_argument('--out', required=True)
    args = ap.parse_args()
    if args.cmd == 'score':
        # Same offline model snapshots as dreambooth_score.py.
        os.environ['HF_HOME'] = args.hf_home
        os.environ['HF_HUB_OFFLINE'] = '1'
        with open(args.prompts, encoding='utf-8') as f:
            prompts = [line.strip() for line in f if line.strip()]
        result = score(args.root, prompts, args.device)
    else:
        with open(args.scores, encoding='utf-8') as f:
            result = stats(json.load(f))
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=1)
    if args.cmd == 'stats':
        print(json.dumps(result['calls'], indent=1))


if __name__ == '__main__':
    main()
