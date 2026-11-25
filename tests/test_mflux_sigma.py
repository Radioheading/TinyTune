"""Tests for ``examples.dreambooth.mflux_sigma``.

The reference numbers are K2c's (#16 06:04), computed on M5 with mflux's own
``Config(num_inference_steps=500)`` scheduler at 512^2: quantiles
10/25/50/75/90% of the training sigma 0.024 / 0.069 / 0.18 / 0.40 / 0.66 and
P(sigma > 0.9) 0.024. Quantiles of the 500-point grid are compared to the
printed 2-3 digits.
"""
import torch

from examples.dreambooth import mflux_sigma


def test_grid_matches_mflux_500_steps():
    grid = mflux_sigma.sigma_grid(1024, 500)
    assert grid.shape == (500,) and grid[0] == 1.0
    q = torch.quantile(grid, torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9]))
    ref = torch.tensor([0.024, 0.069, 0.18, 0.40, 0.66])
    assert torch.allclose(q, ref, atol=6e-3), q
    assert abs((grid > 0.9).float().mean().item() - 0.024) < 1e-3


def test_sample_draws_grid_points():
    torch.manual_seed(0)
    grid = mflux_sigma.sigma_grid(1024, 500)
    s = mflux_sigma.sample(grid, 4096, "cpu")
    assert torch.isin(s, grid).all()
    assert abs(s.median().item() - 0.18) < 0.02
