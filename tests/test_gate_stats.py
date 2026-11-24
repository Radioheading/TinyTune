"""Gate 1 statistics on synthetic data with known variance components."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from benchmark import gate_stats  # pylint: disable=wrong-import-position


def _synthetic(rng, shape, sds, shift=0.0):
    """Delta = shift + cluster + prompt + seed effects, as [c, p, s] arrays."""
    n_c, n_p, n_s = shape
    sd_c, sd_p, sd_s = sds
    x = rng.normal(0, sd_c, size=(n_c, 1, 1))
    x = x + rng.normal(0, sd_p, size=(n_c, n_p, 1))
    x = x + rng.normal(0, sd_s, size=(n_c, n_p, n_s))
    return list(shift + x)


def test_variance_components_recover_truth():
    rng = np.random.default_rng(0)
    var = gate_stats.variance_components(
        _synthetic(rng, (400, 25, 4), (0.02, 0.03, 0.05)))
    # With 400 clusters the moment estimates land within ~15% of the truth.
    np.testing.assert_allclose([var['cluster'], var['prompt'], var['seed']],
                               [0.02**2, 0.03**2, 0.05**2],
                               rtol=0.15)


def test_bootstrap_ci_covers_truth():
    rng = np.random.default_rng(1)
    trials = 200
    hits = 0
    for _ in range(trials):
        x = _synthetic(rng, (9, 25, 4), (0.01, 0.03, 0.05), shift=-0.01)
        boot = gate_stats.hier_bootstrap(x, 2000, rng)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        hits += lo < -0.01 < hi
    # The percentile bootstrap with 9 clusters under-covers slightly
    # (94% measured over 300 trials); 95% nominal, accept >= 85%.
    assert hits / trials >= 0.85, hits / trials


def test_predicted_halfwidth_matches_bootstrap():
    rng = np.random.default_rng(2)
    sds = (0.01, 0.03, 0.05)
    x = _synthetic(rng, (9, 25, 4), sds)
    boot = gate_stats.hier_bootstrap(x, 20000, rng)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    var = {'cluster': sds[0]**2, 'prompt': sds[1]**2, 'seed': sds[2]**2}
    np.testing.assert_allclose((hi - lo) / 2,
                               gate_stats.predicted_halfwidth(var, 9, 25, 4),
                               rtol=0.5)


def test_manifest_from_tree(tmp_path):
    for run in ('base', 'none_s0', 'w8a8g8_s2'):
        (tmp_path / 'dog' / run).mkdir(parents=True)
        (tmp_path / 'dog' / run / 'scores.json').write_text('{}')
    (tmp_path / 'dog' / 'none_s1').mkdir()  # still generating: no scores
    rows = gate_stats.manifest_from_tree(str(tmp_path))
    got = sorted((r['subject'], r['train_seed'], r['arm']) for r in rows)
    assert got == [('dog', '-', 'base'), ('dog', '0', 'none'),
                   ('dog', '2', 'w8a8g8')]
