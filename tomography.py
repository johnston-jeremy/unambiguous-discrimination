"""The active four-dimensional tomography setup in sequential_ud.py."""

import numpy as np

from sequential import channel_set, eigenvalue_sweep, epsilon_sweep, prior, random_probe


def hk_gram(d, m=1, amp=None):
    """Gram matrix of the Ha–Kwon orbits from gram_hk.py."""
    g = int(np.gcd(d, m))
    n = d // g
    if n < 2:
        raise ValueError("need gcd(d, m) < d")
    phi = -np.pi / n
    if amp is None:
        amp = np.full(d, 1.0 / np.sqrt(n))
    amp = np.asarray(amp, dtype=float).reshape(d)
    states = np.zeros((d, d), dtype=complex)
    col = 0
    for r in range(g):
        orbit = [(k * m + r) % d for k in range(n)]
        for k in range(n):
            for offset in range(n):
                row = orbit[(k + offset) % n]
                states[row, col] = np.exp(1j * offset * phi) * amp[row]
            col += 1
    return states.conj().T @ states


def epm(matrix, samples, pi):
    """Equal probability measurement curve."""
    theta_max = np.linalg.eig(matrix)[0].real.min()
    points = []
    for theta in np.linspace(0.01, 0.99, samples) * theta_max:
        alpha = np.ones(len(pi)) * theta
        scale = np.diag(1 / np.sqrt(1 - alpha))
        residual = scale @ (matrix - np.diag(alpha)) @ scale
        beta = np.ones(len(pi)) * np.linalg.eig(residual)[0].real.min()
        points.append((pi @ (1 / alpha), pi @ (1 / beta)))
    return np.array(points).T


def tomography():
    n, samples = 4, 60
    rng = np.random.RandomState(2)
    pi = prior(rng, n)
    # The original drew a probe and channels before replacing G with hk_gram.
    # Retain those draws so that the same random numbers reach the amplitudes.
    random_probe(rng, n)
    channel_set(rng, n, n, n)
    amp = rng.rand(n, 1)
    amp = amp / np.linalg.norm(amp) ** 2
    matrix = hk_gram(n, m=1, amp=amp)
    taus = np.linspace(1.07, 5, samples)
    epsilon, histories = epsilon_sweep(matrix, pi, pi, taus, "mse")
    return {
        "fig8_4": histories[4],
        "fig8_16": histories[16],
        "fig9_epsilon": epsilon,
        "fig9_theta": eigenvalue_sweep(matrix, pi, pi, samples, "mse"),
        "fig9_epm": epm(matrix, samples, pi),
    }
