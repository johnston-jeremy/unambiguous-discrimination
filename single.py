"""Single-observer experiments for Figures 1–4.

The channel is represented by its vertically stacked Kraus operators.
Keep PyTorch complex64 for channel sampling and log-det differentiation.
The projected updates and barrier linear systems use NumPy.
"""

import cvxpy as cp
import numpy as np
import torch as th

from optimization import channel_products, dual_gradient, solve


def sample_channels(n=4, m=4, rank=2):
    channels = []
    for _ in range(m):
        unitaries = [th.linalg.qr(th.randn((n, n), dtype=th.cfloat))[0] for _ in range(rank)]
        weights = th.ones(rank) / rank
        channels.append(th.cat([weights[i] ** 0.5 * u for i, u in enumerate(unitaries)]))
    return channels


def gram(channels, probe):
    if th.is_tensor(probe):
        states = th.stack([v @ probe for v in channels]).T
    else:
        # Projected gradients may promote the probe to complex128.
        states = th.from_numpy(np.stack([v.numpy() @ probe for v in channels]).T)
    return states.T.conj() @ states


def state_opt_logdet(channels, initial, stepsize, iterations):
    probe = initial.detach().clone()
    history = []
    for _ in range(iterations):
        probe.requires_grad_(True)
        objective = th.logdet(gram(channels, probe)).real
        objective.backward()
        with th.no_grad():
            probe = probe + stepsize * probe.grad
            probe = probe / probe.norm()
        history.append(objective.item())
    return probe.detach(), np.asarray(history)


def mutual_information(prior, alpha):
    x = prior * (1 - alpha)
    return x @ th.log(x / x.sum()) - prior @ th.log(prior)


def barrier_mi(prior, matrix):
    """MI branch of solve_unambiguous_barrier, including all 30 × 100 steps."""
    p = prior.detach().numpy()
    x = np.ones(len(p)) * np.min(np.linalg.eig(matrix)[0]) / 2
    scale = 1
    history = []
    for _ in range(30):
        for _ in range(100):
            inv = np.linalg.inv(matrix - np.diag(x))
            hessian = inv * inv.conj()
            y = np.log((p @ (1 - x)) / (1 - x))
            cost_gradient = -(p * y + p * np.log(1 / p))
            g = scale * cost_gradient + np.diag(inv) - 1 / x
            delta = np.linalg.solve(hessian + np.diag(x ** (-2)), -g)
            x = x + 0.1 * delta
            history.append(mutual_information(prior.double(), th.from_numpy(x.real)).item())
        scale *= 2
    return x.real, np.asarray(history)


def _joint_problem(prior, objective):
    """Parameterized subproblem and the matrix needed for the probe update."""
    m = len(prior)
    if objective == "min":
        alpha = cp.Variable(m, nonneg=True)
        matrix = cp.Parameter((m, m), complex=True)
        psd = matrix - cp.diag(alpha) >> 0
        problem = cp.Problem(cp.Maximize(cp.min(alpha)), [psd, alpha <= 1])
        return problem, (matrix,), psd

    re = cp.Parameter((m, m))
    im = cp.Parameter((m, m))
    y = cp.Variable((m, m), hermitian=True)
    if objective == "pd":
        nu = cp.Variable(m, nonneg=True)
        cost = cp.trace(cp.real(y) @ re) - cp.trace(cp.imag(y) @ im) + cp.sum(nu)
        problem = cp.Problem(cp.Minimize(cost), [nu >= prior - cp.diag(cp.real(y)), y >> 0])
    elif objective == "mi":
        lam = cp.Variable(1, nonneg=True)
        x = cp.multiply(prior, 1 + cp.log(lam) - cp.log(prior))
        cost = (
            -cp.real(cp.trace(y @ (re + 1j * im)))
            - lam
            + cp.sum(cp.minimum(cp.diag(cp.real(y)), x))
            + prior @ np.log(prior)
        )
        problem = cp.Problem(cp.Maximize(cost), [y >> 0])
    else:
        raise ValueError(f"Unknown objective {objective!r}")
    return problem, (re, im), y


def projected_gradient(channels, initial, prior, objective, stepsize, iterations, tol=1e-8):
    """Common loop from pg, pg_minrate and pg_mi.

    Figure 2 uses objective values before the update. The stopping rule uses
    changes in the step norm, which the source also recorded in a later file.
    """
    probe = initial.detach().numpy()
    identity = th.eye(len(probe), dtype=th.cfloat)
    products = channel_products(th.stack([v @ identity for v in channels]).numpy())
    problem, parameters, dual = _joint_problem(prior.numpy(), objective)
    values = []
    previous_step = None
    for _ in range(iterations):
        matrix = gram(channels, probe).numpy()
        if objective == "min":
            parameters[0].value = matrix.astype(complex)
        else:
            parameters[0].value = matrix.real
            parameters[1].value = matrix.imag
        # The original three projected-gradient routines use CVXPY's default solver.
        solve(problem, solver=None)
        y = dual.dual_value if objective == "min" else dual.value
        values.append(-problem.value if objective == "mi" else problem.value)
        before = probe
        probe = probe + stepsize * dual_gradient(y, products) @ probe
        probe = probe / np.linalg.norm(probe)
        step = np.linalg.norm(probe - before)
        if previous_step is not None and abs(step - previous_step) < tol:
            break
        previous_step = step
    return probe, np.asarray(values).reshape(-1)


def _score(channels, probe, prior, objective):
    """Evaluate one POVM on a fixed probe for the CDF experiment."""
    matrix = gram(channels, probe).detach().numpy()
    if objective == "mi":
        alpha, _ = barrier_mi(prior, matrix)
        return mutual_information(prior, th.from_numpy(alpha).float()).item()
    m = len(prior)
    alpha = cp.Variable(m, nonneg=True)
    # Preserve the real-block parameterization used for the two SDP scores.
    gre = cp.Parameter((m, m), value=matrix.real)
    gim = cp.Parameter((m, m), value=matrix.imag)
    t = cp.Parameter(value=0)
    re = gre - cp.diag(alpha) - t * np.eye(m)
    block = cp.bmat([[re, -gim], [gim, re]])
    score = prior.numpy() @ alpha if objective == "pd" else cp.min(alpha)
    problem = cp.Problem(cp.Maximize(score), [block >> 0, alpha <= 1])
    solve(problem)
    # This experiment uses a uniform prior.
    return sum(alpha.value) / m if objective == "pd" else np.min(alpha.value)


def _bound(channels, prior, objective):
    """Three relaxations used by the dual-value curves in Figure 4."""
    m = len(channels)
    n = channels[0].shape[1]
    identity = th.eye(n, dtype=th.cfloat)
    v = [u @ identity for u in channels]
    products = [[(a.T.conj() @ b).to(th.cdouble).numpy() for b in v] for a in v]
    if objective == "pd":
        # joint_opt_relaxed_complex supplies the 'bound joint relaxed' series.
        alpha = cp.Variable(m, nonneg=True)
        state = cp.Variable((n, n), hermitian=True)
        matrix = cp.Variable((m, m), hermitian=True)
        constraints = [
            matrix - cp.diag(alpha) >> 0,
            state >> 0,
            state << np.eye(n),
            cp.trace(state) == 1,
            alpha <= 1,
        ]
        for i in range(m):
            for j in range(m):
                constraints.append(matrix[i, j] == cp.trace(products[i][j] @ state))
        problem = cp.Problem(cp.Maximize(cp.sum(alpha) / m), constraints)
        solve(problem)
        return sum(alpha.value) / m

    y = cp.Variable((m, m), hermitian=True)
    r = cp.Variable(1)
    z = sum(products[i][j] * y[i, j] for i in range(m) for j in range(m))
    if objective == "min":
        t = cp.Variable(m, nonneg=True)
        lam = cp.Variable(m, nonneg=True)
        cost = r + cp.sum(t)
        constraints = [
            y >> 0,
            -lam + t >= -cp.real(cp.diag(y)),
            z << r * np.eye(n),
            cp.sum(lam) == 1,
        ]
    elif objective == "mi":
        p = prior.numpy()
        lam = cp.Variable(1, nonneg=True)
        x = cp.multiply(p, 1 + cp.log(lam) - cp.log(p))
        cost = r - (-lam + cp.sum(cp.minimum(cp.diag(cp.real(y)), x)) + p @ np.log(p))
        constraints = [y >> 0, z << r * np.eye(n)]
    else:
        raise ValueError(f"Unknown objective {objective!r}")
    problem = cp.Problem(cp.Minimize(cost), constraints)
    solve(problem)
    return problem.value


def cdf(samples):
    """Return [objective, design, sample] for the three uniform-prior experiments."""
    prior = th.ones(4) / 4
    initial = th.ones(4, dtype=th.cfloat) / 2
    result = np.empty((3, 3, samples))
    for row, objective in enumerate(("pd", "min", "mi")):
        for index in range(samples):
            channels = sample_channels()
            bound = _bound(channels, prior, objective)
            joint, _ = projected_gradient(channels, initial, prior, objective, 0.05, 400)
            separate, _ = state_opt_logdet(channels, initial, 0.05, 400)
            result[row, :, index] = (
                _score(channels, separate, prior, objective),
                _score(channels, joint, prior, objective),
                bound,
            )
    return result
