"""Sequential UCD and the POVM subproblems shared with tomography."""

import cvxpy as cp
import numpy as np

from optimization import channel_products, dual_gradient, solve


def channel_set(rng, n, m, rank):
    channels = []
    for _ in range(m):
        matrices = [
            np.linalg.qr(rng.randn(n, n) + 1j * rng.randn(n, n))[0] for _ in range(rank)
        ]
        probabilities = np.ones(rank) / rank
        channels.append(
            np.concatenate(
                [probabilities[i] ** 0.5 * unitary for i, unitary in enumerate(matrices)]
            )
        )
    return channels


def prior(rng, n):
    weights = rng.exponential(scale=1, size=n)
    return weights / weights.sum()


def random_probe(rng, n):
    state = rng.randn(1, n) + 1j * rng.randn(1, n)
    return (state / np.linalg.norm(state, axis=-1, keepdims=True)).squeeze()


def gram(channels, probe):
    states = np.stack([v @ probe for v in channels]).T
    return states.T.conj() @ states


def opt_logdet(channels, initial):
    products = channel_products([v @ np.eye(len(initial)) for v in channels])
    probe = initial
    for _ in range(100):
        inverse = np.linalg.inv(gram(channels, probe))
        probe = probe + dual_gradient(inverse, products) @ probe
        probe = probe / np.linalg.norm(probe)
    return probe


def _residual(matrix, alpha, beta):
    return matrix - cp.diag(alpha) - cp.diag(beta) + cp.diag(cp.multiply(alpha, beta))


def _objective(x, pi, metric):
    if metric == "pd":
        return cp.Maximize(pi @ x)
    if metric == "mse":
        return cp.Minimize(cp.sum(cp.inv_pos(x)))
    raise ValueError(f"Unknown metric {metric!r}")


def bob_problem(pi, metric):
    m = len(pi)
    alpha = cp.Variable(m, nonneg=True, name="alpha")
    matrix = cp.Parameter((m, m), complex=True, name="G")
    t = cp.Parameter(name="t")
    return cp.Problem(
        _objective(alpha, pi, metric), [matrix - cp.diag(alpha) >> t * np.eye(m), alpha <= 1]
    )


def charlie_problem(pi, metric):
    m = len(pi)
    beta = cp.Variable(m, nonneg=True, name="beta")
    matrix = cp.Parameter((m, m), complex=True, name="G")
    alpha = cp.Parameter(m, name="alpha")
    return cp.Problem(
        _objective(beta, pi, metric), [_residual(matrix, alpha, beta) >> 0, beta <= 1]
    )


def _bob_update(pi, metric, *, pareto=False):
    m = len(pi)
    alpha = cp.Variable(m, nonneg=True, name="alpha")
    beta = cp.Parameter(m, name="beta")
    matrix = cp.Parameter((m, m), complex=True, name="G")
    h = _residual(matrix, alpha, beta)
    if pareto:
        # The order of these PSD constraints determines the duals used by MGA.
        return cp.Problem(
            cp.Maximize(pi @ alpha), [matrix - cp.diag(alpha) >> 0, h >> 0, alpha <= 1]
        )
    t = cp.Variable(1, nonneg=True)
    epsilon = cp.Parameter(name="epsilon")
    target = pi @ alpha >= epsilon if metric == "pd" else cp.sum(cp.inv_pos(alpha)) <= epsilon
    return cp.Problem(
        cp.Minimize(-t), [matrix - cp.diag(alpha) >> 0, h >> t * np.eye(m), alpha <= 1, target]
    )


def altopt(update, charlie, pi_b, pi_c, metric, *, tol=1e-3, maxiter=500):
    """Alternate from zero beta. Always return both solutions and both histories."""
    beta = np.zeros(len(pi_b))
    bob_history, charlie_history = [], []
    step = 0.9
    for _ in range(maxiter):
        update.param_dict["beta"].value = beta
        solve(update)
        alpha = update.var_dict["alpha"].value
        charlie.param_dict["alpha"].value = alpha
        solve(charlie)
        beta = step * charlie.var_dict["beta"].value + (1 - step) * beta
        if metric == "pd":
            bob_history.append(pi_b @ alpha)
            charlie_history.append(pi_c @ beta)
        else:
            bob_history.append(pi_b @ (1 / alpha - pi_b))
            charlie_history.append(pi_c @ (1 / beta - pi_c))
        if (
            len(bob_history) > 1
            and abs(bob_history[-1] - bob_history[-2]) < tol
            and abs(charlie_history[-1] - charlie_history[-2]) < tol
        ):
            break
    return alpha, beta, np.array(bob_history), np.array(charlie_history)


def _problems(pi_b, pi_c, metric):
    update = _bob_update(pi_b, metric)
    bob = bob_problem(pi_b, metric)
    bob.param_dict["t"].value = 0
    charlie = charlie_problem(pi_c, metric)
    return update, bob, charlie


def epsilon_sweep(matrix, pi_b, pi_c, taus, metric="pd", *, convergence=False):
    """Evaluate the epsilon method at fixed G. Return endpoints and full histories."""
    update, bob, charlie = _problems(pi_b, pi_c, metric)
    for problem in (update, bob, charlie):
        problem.param_dict["G"].value = matrix
    solve(bob)
    histories = []
    options = {"tol": 0, "maxiter": 20} if convergence else {}
    for tau in taus:
        update.param_dict["epsilon"].value = tau * bob.value
        _, _, h_bob, h_charlie = altopt(update, charlie, pi_b, pi_c, metric, **options)
        histories.append(np.stack((h_bob, h_charlie)))
    return np.stack([h[:, -1] for h in histories], axis=1), histories


def eigenvalue_sweep(matrix, pi_b, pi_c, samples, metric="pd"):
    bob = bob_problem(pi_b, metric)
    charlie = charlie_problem(pi_c, metric)
    theta_max = np.linalg.eig(matrix)[0].real.min()
    low, high = (0.001, 0.9999) if metric == "pd" else (0.1, 0.92)
    taus = np.logspace(np.log10(low), np.log10(high), samples)
    bob.param_dict["G"].value = matrix
    charlie.param_dict["G"].value = matrix
    points = []
    for tau in taus:
        bob.param_dict["t"].value = tau * theta_max
        solve(bob)
        alpha = bob.var_dict["alpha"].value
        charlie.param_dict["alpha"].value = alpha
        solve(charlie)
        beta = charlie.var_dict["beta"].value
        if metric == "pd":
            points.append((pi_b @ alpha, pi_c @ beta))
        else:
            # The source omits the prior offset for the eigenvalue and EPM curves.
            points.append((pi_b @ (1 / alpha), pi_c @ (1 / beta)))
    return np.array(points).T


def _simplex_direction(gradients):
    weights = cp.Variable(len(gradients), nonneg=True)
    real = np.stack([g.real for g in gradients]).T
    imag = np.stack([g.imag for g in gradients]).T
    cost = cp.sum_squares(real @ weights) + cp.sum_squares(imag @ weights)
    problem = cp.Problem(cp.Minimize(cost), [cp.sum(weights) == 1])
    solve(problem)
    return sum(w * g for w, g in zip(weights.value, gradients, strict=True))


def mgda(channels, initial, pi_b, pi_c, tau, iterations, stepsize=0.05):
    """Epsilon branch of the multiple-gradient algorithm for Figures 6 and 7."""
    products = channel_products([v @ np.eye(len(initial)) for v in channels])
    update, bob, charlie = _problems(pi_b, pi_c, "pd")
    pareto = _bob_update(pi_b, "pd", pareto=True)
    probe = initial
    scores = []
    for _ in range(iterations):
        matrix = gram(channels, probe)
        for problem in (bob, update, charlie, pareto):
            problem.param_dict["G"].value = matrix
        solve(bob)
        update.param_dict["epsilon"].value = tau * bob.value
        alpha, beta, _, _ = altopt(update, charlie, pi_b, pi_c, "pd")
        pareto.param_dict["beta"].value = beta
        solve(pareto)
        x, y = pareto.constraints[0].dual_value, pareto.constraints[1].dual_value
        grad_bob = dual_gradient(x + y, products) @ probe
        grad_charlie = dual_gradient(charlie.constraints[0].dual_value, products) @ probe
        direction = _simplex_direction([grad_bob, grad_charlie])
        norm = np.linalg.norm(direction)
        if not np.isfinite(norm) or norm == 0:
            raise ArithmeticError("MGA returned a zero or non-finite update direction")
        probe = probe + stepsize * direction / norm
        probe = probe / np.linalg.norm(probe)
        scores.append((alpha @ pi_b, beta @ pi_c))
    return probe, np.array(scores).T


def tradeoff(channels, initial, pi_b, pi_c):
    separate = gram(channels, opt_logdet(channels, initial))
    taus = np.flip(np.linspace(0.01, 0.999, 40))
    alt, _ = epsilon_sweep(separate, pi_b, pi_c, taus)
    eigen = eigenvalue_sweep(separate, pi_b, pi_c, 20)
    joint = []
    # The 11 interior points retained in Figure 7, in the original grid order.
    for tau in [*(np.arange(8) / 10 + 0.1), 0.82, 0.88, 0.99]:
        probe, _ = mgda(channels, initial, pi_b, pi_c, tau, 400)
        point, _ = epsilon_sweep(gram(channels, probe), pi_b, pi_c, [tau])
        joint.append(point[:, 0])
    return {"fig7_joint": np.stack(joint, axis=1), "fig7_altopt": alt, "fig7_heuristic": eigen}
