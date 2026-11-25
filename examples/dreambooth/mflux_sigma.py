"""The training sigma grid of the mflux FLUX.2 trainer (diagnostic, #16).

mflux (read at 0.24.0) draws a training timestep as an index uniform over
``Config(num_inference_steps=steps).scheduler.sigmas[:steps]``. For FLUX.2 that
grid is ``linspace(1, 1/steps, steps)`` shifted by ``exp(mu) / (exp(mu) +
1/s - 1)`` with mu extrapolated linearly in ``steps`` from the empirical fits
at 10 and 200 steps (``FlowMatchEulerDiscreteScheduler._compute_empirical_mu``).
With ``steps = 500`` at 512^2 (1024 tokens) mu is -1.51 and the median sigma
is 0.18, against 0.5 for the U(0, 1) of the diffusers recipe.
"""
import math

import torch


def empirical_mu(image_seq_len, num_steps):
    """mflux's FLUX.2 sigma shift for a sequence length and step count."""
    a1, b1 = 8.73809524e-05, 1.89833333
    a2, b2 = 0.00016927, 0.45666666
    if image_seq_len > 4300:
        return a2 * image_seq_len + b2
    m_200 = a2 * image_seq_len + b2
    m_10 = a1 * image_seq_len + b1
    a = (m_200 - m_10) / 190.0
    return a * num_steps + m_200 - 200.0 * a


def sigma_grid(image_seq_len, num_steps):
    """The num_steps sigmas mflux trains on (float32, descending)."""
    s = torch.linspace(1.0, 1.0 / num_steps, num_steps, dtype=torch.float32)
    e = math.exp(empirical_mu(image_seq_len, num_steps))
    return e / (e + (1.0 / s - 1.0))


def sample(grid, batch_size, device):
    """Sigmas drawn by uniform index over the grid, as mflux does."""
    idx = torch.randint(0, len(grid), (batch_size,), device="cpu")
    return grid[idx].to(device)
