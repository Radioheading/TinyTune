"""P(pass) of the #8 gate when the true Delta is shift, for given variance components (sd)."""
import sys
import numpy as np
sys.path.insert(0, '/home/brucelee/inkling_dm/tinytune_h2')
from benchmark import gate_stats as g  # noqa: E402


def p_pass(sds, design, margin, shift=0.0, two_sided=False, trials=400, seed=0):
    rng = np.random.default_rng(seed)
    n_c, n_p, n_s = design
    ok = 0
    for _ in range(trials):
        x = shift + rng.normal(0, sds[0], (n_c, 1, 1)) + rng.normal(0, sds[1], (n_c, n_p, 1)) \
            + rng.normal(0, sds[2], (n_c, n_p, n_s))
        lo, hi = np.percentile(g.hier_bootstrap(list(x), 2000, rng), [2.5, 97.5])
        ok += (lo > -margin and hi < margin) if two_sided else lo > -margin
    return ok / trials


if __name__ == '__main__':
    sc, sp, ss, margin, two = map(float, sys.argv[1:6])
    for design in [(9, 25, 4), (9, 25, 2), (6, 25, 4), (15, 25, 4)]:
        print(design, [p_pass((sc, sp, ss), design, margin, s, bool(two)) for s in (0.0, -margin / 2)])
