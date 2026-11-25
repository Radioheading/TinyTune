"""Verdicts of infer_quality.py on synthetic scores with known gaps."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from benchmark import infer_quality as iq  # pylint: disable=wrong-import-position


def _scores(shift, noise=0.002, prompts=32, seed=0):
    """bf16 / w8 / candidates; shift[arm] = (dT, clip_i_ref, dino_ref)."""
    rng = np.random.default_rng(seed)
    base_t = rng.uniform(0.28, 0.34, size=prompts)
    rec = {}
    for arm, (dt, ci, di) in shift.items():
        rec[arm] = [{
            'prompt': p,
            'seed': s,
            'clip_t': base_t[p] + dt + rng.normal(0, noise),
            'clip_i_ref': ci + rng.normal(0, noise),
            'dino_ref': di + rng.normal(0, noise),
        } for p in range(prompts) for s in (0, 1)]
    # Seed distance 0.2 for CLIP-I and 0.4 for DINO -> margins 0.02 / 0.04.
    pairs = [{'prompt': p, 'clip_i': 0.8, 'dino': 0.6} for p in range(prompts)]
    return {'records': rec, 'bf16_seed_pairs': pairs}


def _calls(w8a8, keep):
    shift = {
        'bf16': (0, 1, 1),
        'w8': (0, 0.97, 0.95),
        'w8a8': w8a8,
        'w8a8_keep': keep
    }
    return iq.stats(_scores(shift), n_boot=2000)['calls']


def test_on_par():
    calls = _calls((0.0, 0.965, 0.94), (0.0, 0.97, 0.95))
    assert calls['w8a8']['verdict'] == 'on par'
    assert not calls['keep30_recovers']


def test_fidelity_worse_keep_recovers():
    # CLIP-I gap 0.05 > margin 0.02.
    calls = _calls((0.0, 0.92, 0.94), (0.0, 0.965, 0.945))
    assert calls['w8a8'] == {
        'clip_t': 'not worse',
        'fidelity': 'worse',
        'verdict': 'worse'
    }
    assert calls['w8a8_keep']['verdict'] == 'on par'
    assert calls['keep30_recovers']


def test_clip_t_worse_and_undecided():
    calls = _calls((-0.02, 0.97, 0.95), (-0.005, 0.97, 0.95))
    assert calls['w8a8']['clip_t'] == 'worse'
    assert calls['w8a8_keep']['clip_t'] == 'undecided'


def test_higher_clip_t_is_not_worse():
    calls = _calls((0.02, 0.97, 0.95), (0.0, 0.97, 0.95))
    assert calls['w8a8']['clip_t'] == 'not worse'


def test_pilot_without_seed_pairs_has_no_verdict():
    s = _scores({'bf16': (0, 1, 1), 'w8a8': (0, 0.9, 0.9)})
    s['bf16_seed_pairs'] = []
    out = iq.stats(s, n_boot=200)
    assert isinstance(out['calls'], str)
    assert out['paired']['w8a8']['clip_t_vs_bf16']['prompts'] == 32


def test_ref_arm_and_one_seed_with_external_pairs():
    # M5 layout: seed 0 only, Q as the reference arm, s from another run.
    rng = np.random.default_rng(1)
    rec = {}
    for arm, ci in (('bf16', 1.0), ('q', 0.97), ('w8a8', 0.99)):
        rec[arm] = [{
            'prompt': p,
            'seed': 0,
            'clip_t': 0.31 + rng.normal(0, 0.002),
            'clip_i_ref': ci + rng.normal(0, 0.002),
            'dino_ref': ci + rng.normal(0, 0.002),
        } for p in range(32)]
    pairs = [{'prompt': p, 'clip_i': 0.8, 'dino': 0.6} for p in range(32)]
    out = iq.stats({
        'records': rec,
        'bf16_seed_pairs': pairs
    },
                   ref_arm='q',
                   n_boot=2000)
    assert out['calls']['w8a8']['verdict'] == 'on par'
    assert out['calls']['q'] == {'clip_t': 'not worse'}
    assert out['paired']['w8a8']['clip_t_halfwidth'] < 0.004
