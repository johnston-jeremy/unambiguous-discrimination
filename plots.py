"""Render paper figures from numeric arrays. This module never imports a solver."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REFERENCE = Path(__file__).with_name("reference.npz")
FILENAMES = (
    "convergence_logdet",
    "convergence",
    "convergence_alg1",
    "cdf2",
    "altopt_convergence",
    "mga_convergence_obj",
    "tradeoff",
    "altopt_convergence_mse",
    "tradeoff_mse",
)
OBJECTIVES = ("PD", "Min. Cond. Prob.", "MI")


def single_observer(number, values):
    panels = 3 if number in (2, 4) else 1
    fig, axes = plt.subplots(panels, 1, figsize=(5, 6) if panels == 3 else (4, 3))
    axes = np.atleast_1d(axes)
    if number == 1:
        axes[0].plot(values, color="k")
        axes[0].set_ylabel("logdet(G)")
    elif number == 2:
        for ax, series, name in zip(axes, values, OBJECTIVES, strict=True):
            ax.plot(series[:1400], linewidth=2, color="k")
            ax.set_ylabel(name)
    elif number == 3:
        for series, design in zip(values, ("separate", "joint"), strict=True):
            axes[0].plot(series, label=f"Alg. 1, {design}", linewidth=2)
        axes[0].legend(loc="lower right")
        axes[0].set_ylabel("MI")
    else:
        labels = ("Separate design", "Joint design", "Dual value")
        for ax, curves, name in zip(axes, values, OBJECTIVES, strict=True):
            for samples, label in zip(curves, labels, strict=True):
                ax.plot(
                    np.sort(samples),
                    np.arange(len(samples)) / len(samples),
                    label=label,
                    linewidth=2,
                )
            ax.set(xlabel=name, ylabel="CDF")
        axes[0].legend()
    if number != 4:
        axes[-1].set_xlabel("Iteration")
    return fig


def two_observers(number, values):
    fig, axes = plt.subplots(2, 1, figsize=(4, 6 if number == 6 else 4))
    taus = (1.3, 2.1) if number == 8 else (0.5, 0.9)
    stop = -1 if number == 6 else 6
    for ax, (bob, charlie), tau in zip(axes, values, taus, strict=True):
        ax.plot(bob[:stop], color="tab:blue", label="Bob")
        ax.plot(charlie[:stop], color="tab:orange", label="Charlie")
        ax.set(xlabel="iteration", ylabel="MSE" if number == 8 else "PD")
        ax.set_title(r"$\tau = $" + str(tau) if number == 8 else rf"$\tau = {tau}$")
    if number == 6:
        # Preserve the original order of layout and legend placement.
        fig.tight_layout()
    axes[1].legend()
    return fig


def tradeoff(number, data):
    if number == 7:
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(*data["fig7_joint"], label="Joint", color="tab:blue", linewidth=2)
        ax.plot(
            *data["fig7_altopt"],
            label=r"Separate, $\epsilon$-constraint",
            color="tab:green",
            linewidth=2,
        )
        ax.plot(
            *data["fig7_heuristic"],
            label="Separate, Eigenvalue",
            color="tab:green",
            linewidth=2,
            linestyle="--",
        )
        ax.set(xlim=(0, 0.9), ylim=(0, 0.9), xlabel="PD, Bob", ylabel="PD, Charlie")
        if "markers7" in data:
            ax.text(0.3, 0.7, r"$\tau$ = 0.5", fontsize=15)
            ax.text(0.45, 0.35, r"$\tau$ = 0.9", fontsize=15)
    else:
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.plot(*data["fig9_epm"], label="EPM", color="tab:green", linewidth=2)
        ax.plot(
            *data["fig9_theta"], label="Eigenvalue constraint", color="tab:orange", linewidth=2
        )
        ax.plot(
            *data["fig9_epsilon"], label=r"$\epsilon$-constraint", color="tab:blue", linewidth=2
        )
        ax.set(
            xlim=(1.5, 8),
            ylim=(1.5, 8),
            xlabel="Normalized MSE, Bob",
            ylabel="Normalized MSE, Charlie",
        )
    # Hand-placed circles apply only to the archived plots.
    if f"markers{number}" in data:
        ax.plot(
            *data[f"markers{number}"],
            marker="o",
            fillstyle="none",
            linestyle="none",
            markersize=10,
            color="k",
        )
    ax.legend()
    return fig


def make_figure(number, data):
    if number in (1, 2, 3, 4):
        fig = single_observer(number, data[f"fig{number}"])
    elif number in (5, 6, 8):
        values = (data["fig8_4"], data["fig8_16"]) if number == 8 else data[f"fig{number}"]
        fig = two_observers(number, values)
    elif number in (7, 9):
        fig = tradeoff(number, data)
    else:
        raise ValueError("Figure number must be between 1 and 9")
    for ax in fig.axes:
        ax.grid(linestyle="--")
    if number != 6:
        fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=REFERENCE, help="Numeric .npz archive")
    parser.add_argument(
        "--out", type=Path, default=Path("figures"), help="New output directory"
    )
    args = parser.parse_args()
    plt.switch_backend("Agg")
    with np.load(args.input, allow_pickle=False) as data:
        numbers = [
            i for i in range(1, 10) if any(k.split("_")[0] == f"fig{i}" for k in data.files)
        ]
        if not numbers:
            parser.error("No figure data in this archive")
        args.out.mkdir(parents=True, exist_ok=False)
        for i in numbers:
            fig = make_figure(i, data)
            path = args.out / f"{i:02d}_{FILENAMES[i - 1]}.pdf"
            fig.savefig(path)
            plt.close(fig)
            print(path)


if __name__ == "__main__":
    main()
