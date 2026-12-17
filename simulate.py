"""Run one explicitly selected experiment and save a new numeric archive."""

import argparse
from pathlib import Path

import numpy as np

REFERENCE = Path(__file__).with_name("reference.npz")


def single_experiment(number, samples):
    import torch as th
    import single

    with th.random.fork_rng(devices=[]):
        th.manual_seed(1)
        if number == 4:
            return {"fig4": single.cdf(samples)}
        prior = th.rand(4)
        prior = prior / prior.sum()
        initial = th.ones(4, dtype=th.cfloat) / 2
        channels = single.sample_channels()
        if number == 1:
            _, history = single.state_opt_logdet(channels, initial, 0.01, 400)
            return {"fig1": history}
        if number == 2:
            histories = []
            for objective in ("pd", "min", "mi"):
                _, history = single.projected_gradient(
                    channels, initial, prior, objective, 0.01, 2000, tol=0
                )
                histories.append(history)
            return {"fig2": np.stack(histories)}
        # The source runs the barrier on two saved probes for Figure 3.
        with np.load(REFERENCE, allow_pickle=False) as data:
            histories = []
            # The first checkpoint was a Torch tensor and the second was NumPy.
            for probe in (th.from_numpy(data["separate3"]), data["joint3"]):
                matrix = single.gram(channels, probe).numpy()
                _, history = single.barrier_mi(prior, matrix)
                histories.append(history)
            return {"fig3": np.stack(histories)}


def sequential_experiment(number):
    import sequential as seq

    rng = np.random.RandomState(0)
    initial = seq.random_probe(rng, 4)
    channels = seq.channel_set(rng, 4, 4, 2)
    pi_b, pi_c = seq.prior(rng, 4), seq.prior(rng, 4)
    taus = (0.5, 0.9)
    if number == 5:
        with np.load(REFERENCE, allow_pickle=False) as data:
            matrix = seq.gram(channels, data["probe5"])
        _, histories = seq.epsilon_sweep(matrix, pi_b, pi_c, taus, convergence=True)
        return {"fig5": np.stack(histories)}
    if number == 6:
        histories = []
        for tau in taus:
            _, history = seq.mgda(channels, initial, pi_b, pi_c, tau, 1000)
            histories.append(history)
        return {"fig6": np.stack(histories)}
    return seq.tradeoff(channels, initial, pi_b, pi_c)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "experiment",
        choices=["1", "2", "3", "4", "5", "6", "7", "tomography"],
        help="Figure number, or tomography for Figures 8 and 9 together",
    )
    parser.add_argument("--samples", type=int, help="Figure 4 only, default 990 per objective")
    parser.add_argument("--out", type=Path, required=True, help="New .npz path")
    args = parser.parse_args()
    if args.samples is not None and (args.experiment != "4" or args.samples < 1):
        parser.error("--samples must be positive and can only be used for Figure 4")
    if args.out.suffix != ".npz" or args.out.exists():
        parser.error("Choose a new .npz file. Existing files are protected.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.experiment == "tomography":
        from tomography import tomography

        result = tomography()
    elif int(args.experiment) < 5:
        result = single_experiment(int(args.experiment), args.samples or 990)
    else:
        result = sequential_experiment(int(args.experiment))
    if not all(np.isfinite(x).all() for x in result.values()):
        raise ArithmeticError("Non-finite values in simulation output")
    with args.out.open("xb") as stream:
        np.savez_compressed(stream, **result)
    print(args.out)


if __name__ == "__main__":
    main()
