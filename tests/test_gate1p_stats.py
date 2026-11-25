"""Gate 1' statistics on synthetic gate1 trees with known loss rates."""
import argparse
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from benchmark import gate1p_stats as g  # pylint: disable=wrong-import-position

SUBJECTS = ('dog', 'cat', 'can', 'dog6', 'clock')


def _write_run(root, subject, run, n_lost, rng, *, dino_ok=0.7):
    """100 records (25 prompts x 4 seeds) with exactly n_lost DINO < 0.3."""
    lost = set(rng.choice(100, size=n_lost, replace=False).tolist())
    recs = []
    for i in range(100):
        dino = rng.uniform(
            0.05, 0.29) if i in lost else dino_ok + rng.uniform(-0.05, 0.05)
        recs.append({
            'file': f'p{i // 4:02d}_s{i % 4}.png',
            'prompt': i // 4,
            'seed': i % 4,
            'dino': float(dino),
            'clip_i': float(dino_ok / 0.7 * 0.8 + rng.normal(0, 0.01)),
            'clip_t': float(0.31 + rng.normal(0, 0.01))
        })
    d = os.path.join(root, subject, run)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, 'scores.json'), 'w', encoding='utf-8') as f:
        json.dump({'records': recs}, f)


def _tree(root, lost_fn, cand='w8a8g8', seed=0):
    """Full tree: every subject x arm x seed 0-24, plus a base run."""
    rng = np.random.default_rng(seed)
    for s in SUBJECTS:
        _write_run(root, s, 'base', 0, rng, dino_ok=0.4)
        for arm in ('none', cand):
            for k in range(25):
                _write_run(root, s, f'{arm}_s{k}', lost_fn(s, arm, k), rng)


def _args(root, **kw):
    a = {
        'root': str(root),
        'cand': 'w8a8g8',
        'n_boot': 2000,
        'seed': 0,
        'skip_descriptive': False
    }
    a.update(kw)
    return argparse.Namespace(**a)


def test_lost_threshold_is_strict():
    recs = [{'dino': v} for v in (0.2999, 0.3, 0.31, 0.0)]
    assert g.lost_count(recs) == 2


def test_equal_arms_pass_and_report_zero(tmp_path):
    _tree(tmp_path, lambda s, a, k: 3 if s in ('can', 'clock') else 0)
    res = g.run_gate1p(_args(tmp_path))
    assert res['verdict']['mean_pp'] == 0.0
    assert res['verdict']['ci_pp'] == [0.0, 0.0]
    assert res['verdict']['pass']
    assert res['primary']['can']['n_pairs'] == 20
    assert res['primary']['clock']['n_pairs'] == 20
    assert res['explored']['can']['n_pairs'] == 5
    assert res['explored']['clock']['n_pairs'] == 3
    assert not any(v[a]['flag'] for v in res['guard'].values() for a in v)
    assert set(res['old_15_cluster']) == {'dino', 'clip_i', 'clip_t'}


def test_subjects_weighted_equally(tmp_path):
    # can candidate +10 lost on every seed, clock equal -> pooled 5 pp.
    _tree(
        tmp_path,
        lambda s, a, k: 12 if (s == 'can' and a != 'none') else 2,
    )
    res = g.run_gate1p(_args(tmp_path, skip_descriptive=True))
    assert res['verdict']['mean_pp'] == pytest.approx(5.0)
    assert not res['verdict']['pass']  # upper bound 5.0 is not < 5
    assert res['primary']['can']['mean_pp'] == pytest.approx(10.0)


def test_only_primary_seeds_enter_verdict(tmp_path):
    # Huge differences on explored seeds only must not move the verdict.
    def lost(s, a, k):
        if a != 'none' and ((s == 'can' and k < 5) or (s == 'clock' and k < 3)):
            return 40
        return 1

    _tree(tmp_path, lost)
    res = g.run_gate1p(_args(tmp_path, skip_descriptive=True))
    assert res['verdict']['mean_pp'] == 0.0 and res['verdict']['pass']
    assert res['explored']['can']['mean_pp'] == pytest.approx(39.0)


def test_severe_and_guard_counts(tmp_path):

    def lost(s, a, k):
        if s == 'can':
            return 18 if (a != 'none' and k % 5 == 0) else 17
        if s == 'clock':
            return 10 if (a == 'none' and k == 4) else 0
        return 5 if (s == 'cat' and a != 'none' and k == 1) else 4

    _tree(tmp_path, lost)
    res = g.run_gate1p(_args(tmp_path))
    sev = res['primary']['can']['w8a8g8']['severe']
    assert (sev['count'], sev['of']) == (4, 20)  # seeds 5, 10, 15, 20
    assert res['primary']['can']['none']['severe']['count'] == 0
    assert res['primary']['clock']['none']['severe']['count'] == 1
    assert res['guard']['cat']['w8a8g8']['flag']
    assert not res['guard']['dog']['w8a8g8']['flag']


def test_missing_run_is_an_error(tmp_path):
    _tree(tmp_path, lambda s, a, k: 0)
    os.remove(tmp_path / 'clock' / 'none_s22' / 'scores.json')
    with pytest.raises(SystemExit):
        g.run_gate1p(_args(tmp_path, skip_descriptive=True))


def test_incomplete_run_is_not_scored(tmp_path):
    _tree(tmp_path, lambda s, a, k: 0)
    p = tmp_path / 'can' / 'none_s7' / 'scores.json'
    d = json.loads(p.read_text())
    d['records'] = d['records'][:96]
    p.write_text(json.dumps(d))
    assert g.read_records(str(p)) is None


def test_sign_flip_p_exact():
    assert g.sign_flip_p(np.array([1., 2, 3, 4, 5])) == pytest.approx(2 / 32)
    assert g.sign_flip_p(np.zeros(5)) == 1.0


def test_e6b_uses_seeds_5_to_9(tmp_path):
    _tree(tmp_path, lambda s, a, k: 30 if (a != 'none' and k < 5) else 2)
    res = g.run_e6b(_args(tmp_path, cand=['w8a8g8']))
    main = res['arms']['w8a8g8']['main']
    assert main['n_pairs'] == 5 and main['mean_pp'] == 0.0 and main['pass']
    assert res['arms']['w8a8g8']['descriptive_0_9']['n_pairs'] == 10


def test_progress_reports_counts_only(tmp_path):
    _tree(tmp_path, lambda s, a, k: 50)
    os.remove(tmp_path / 'can' / 'w8a8g8_s24' / 'scores.json')
    res = g.run_progress(_args(tmp_path, cand=['w8a8g8']))
    assert res['can/w8a8g8']['scored'] == 19
    assert res['clock/none']['scored'] == 20
    assert 'lost' not in json.dumps(res)


def test_bootstrap_coverage_under_null():
    """Equal arms with bf16-like noisy rates: 95% CI covers 0 ~ 95% of time.

    Lost counts are Poisson with a run-level random rate (a few severe runs),
    so the paired diff is skewed; the percentile bootstrap with 20 seeds per
    subject should still cover the truth well above 85%.
    """
    rng = np.random.default_rng(1)
    cover, n_rep = 0, 400
    for _ in range(n_rep):
        diffs = {}
        for mean in (4.0, 2.0):  # can, clock
            lam = rng.gamma(0.6, mean / 0.6, size=(2, 20))
            x = rng.poisson(lam)
            diffs[mean] = (x[1] - x[0]).astype(float)
        lo, hi = g.stratified_bootstrap(diffs, 2000, rng)['ci_pp']
        cover += lo <= 0.0 <= hi
    assert cover / n_rep > 0.88
