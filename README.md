# Unambiguous channel discrimination and sequential tomography

This folder contains the plotting data for Figures 1–9 and the associated Python experiments. Keep the files together. No parent checkout, original results directory or pickle files are needed.

## Redraw the figures

From this directory, with Python 3.12 in a virtual environment, run

```sh
python -m pip install numpy==2.3.3 matplotlib==3.10.6
python plots.py --out figures
```

This reads `reference.npz` and writes nine numbered PDFs to a new directory. It uses no optimizer or solver license. The archive contains numeric arrays, including the saved probes used by Figures 3 and 5. Use `np.load("reference.npz", allow_pickle=False)` to inspect them. The plotting code applies the original iteration cutoffs.

## Run a new experiment

Install the full set of dependencies and run the checks first. These checks use fixed data and block solver calls.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python simulate.py --help
```

The following example starts a new Figure 1 calculation and plots its output.

```sh
python simulate.py 1 --out runs/logdet.npz
python plots.py --input runs/logdet.npz --out runs/logdet_figures
```

Choose a new output path for each command. Figures 4–9 require a working MOSEK installation and license. Figure 2 uses CVXPY's default solver selection, which can also select MOSEK. No credentials or license files are included. The dependency versions reflect the environment used for the checks.

| Argument | Figure and calculation | Main code |
|---|---|---|
| `1` | Log-determinant convergence | `single.state_opt_logdet` |
| `2` | Joint design for detection probability, minimum conditional probability and mutual information | `single.projected_gradient` |
| `3` | Mutual information barrier histories for two saved probes | `single.barrier_mi` |
| `4` | Separate, joint and bound empirical CDFs | `single.cdf` |
| `5` | Alternating optimization for a saved separate probe | `sequential.epsilon_sweep` |
| `6` | Multiple-gradient algorithm at two values of τ | `sequential.mgda` |
| `7` | Joint and separate tradeoffs | `sequential.tradeoff` |
| `tomography` | Figures 8 and 9, convergence and MSE tradeoffs | `tomography.tomography` |

Figure 4 can be expensive. Use `--samples N` to change the number of draws per objective. The default of 990 matches the saved series lengths. All experiments write numeric arrays. Imports never launch an experiment.

## What the archive establishes

The plotted coordinates and rendered pixels for all nine figures matched the original plotting functions in the same Matplotlib environment. The original PDFs used older Matplotlib versions, so PDF bytes can differ. The refactor was checked using model construction, fixed inputs and mocked solver responses. The research simulations were not rerun. Use the archive for the paper figures. Fresh runs depend on the solver and the reconstructed settings below.

### Source and reconstruction notes

- **Figures 1–3.** The source is `unambiguous.py` with channels from `misc.py`. The convergence setup uses Torch seed 1, four rank-two channels, a random prior and step size 0.01. Figure 1 uses 400 steps to match the saved trajectory. Figure 2 records the objective before each update, as in the archived `convergence3.npy` and the commented history lines. The later active code recorded changes in the probe. The step norm still controls early stopping, which is disabled for Figure 2. Figure 3 uses the two saved probes from `convergence3_grad.npy` and the source's 30 × 100 iterations with multiplier 2.
- **Figure 4.** The original driver resumed a partially saved experiment and contained a debugger stop. The new driver computes the three plotted series from scratch, using a uniform prior, 400 iterations and step size 0.05. Seed 1 makes the new draws repeatable. The historical random state was unavailable. The paper describes 1,000 instances. Each of the nine archived series contains 990 values.
- **Figures 5–7.** The source is `sequential_ud.py` with NumPy seed 0. Priors and the initial probe are passed explicitly. The alternating optimizer returns both solutions and both histories, fixing an incompatible two-value unpack in the original MGA caller. The PD tradeoff uses the PD histories. A later version of the sweep returned reciprocal MSE expressions even in its PD branch. The eleven interior joint points match selected saved τ values to eight decimal places. The two hand-added endpoints and the circled annotations appear only in the archived figures. The new sweep uses the original 400-step histories' grid, while Figure 6 uses 1,000 steps.
- **Figures 8–9.** The paper plots use the saved unsuffixed MSE arrays. The separate files ending in `_n=4` contain different values. New runs follow the current four-dimensional code in `sequential_ud.py` and `gram_hk.py`, with seed 2, a sampled prior and the source's division by the squared amplitude norm. The epsilon history subtracts the prior offset, while the eigenvalue and EPM curves omit it. Those source conventions differ from parts of the manuscript description and warrant review before interpreting a new experiment.

The refactor keeps the source's solver choices, uses the SciPy canonicalization backend per solve, and makes NumPy and Torch conversions explicit. Simulation output is separate from the reference data.
