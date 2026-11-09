"""
FYS-STK3155 Project 2: regression and classification with a feed-forward
neural network written from scratch (nn.py).

How to run (from the Code folder, with the Python environment of the README):

    python main.py           parts b, c and d (about 4 minutes with the cached grids)
    python main.py b e       only the named parts
    python main.py all       all parts (part e, MNIST, takes 4 to 8 minutes more)

Each part has its own function below (part_b, part_c, part_d, part_e), which
calls smaller functions, one for each experiment. Every part
- prints its results and also saves them in results/part_X.txt (the numbers
  in the report come from these files), and
- saves its figures as PDF in figures/.

The hyperparameter grids of parts b, c, d and e take several minutes, so they
are saved in results/*.npz and read from there the next time. Delete a file to
compute its grid again (b: about 15 min, c and d: 5 to 10 min each, e: 12 to 25 min).

Data for the regression (parts b-d) are those of Project 1: n = 100 points of
Runge's function with noise sigma = 0.1, split 80/20 into training and test
points (common.split_data). The hyperparameters are chosen by 5-fold
cross-validation on the 80 training points, with the one-standard-error rule;
the test points are only used for the final comparisons with OLS and Project 1.
For MNIST (part e) 10 000 of the training images are a validation set.

LLM-assisted
------------
Tool: Claude (Opus 5.5 and Sonnet 5.5, claude.ai, October-November 2026)
Role: Wrote the file (level 4): the experiments of each part, the logging and
the figures, following the project text and the choices discussed with
andreand (Python scripts instead of notebooks, the Project 1 data and
benchmark, cross-validation with the one-standard-error rule, the grid of
learning rate against epochs, the MNIST weight illustration).
Verification: tests.py, and the checks printed by each part.
"""

import sys
import time
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle
from sklearn.model_selection import KFold

from common import design_matrix, fit_ols, mse, runge, split_data
from nn import NeuralNetwork, accuracy, one_hot, train

# ---------------------------------------------------------------------------
# Settings shared by all parts
# ---------------------------------------------------------------------------

SEED = 42            # the data set of Project 1 we use as our main example
N_MAIN = 100         # number of data points
SIGMA_MAIN = 0.1     # standard deviation of the noise
DEGREE_OLS = 10      # OLS degree chosen by 5-fold cross-validation in Project 1 (part i)

FIGURE_DIR = Path("figures")
RESULT_DIR = Path("results")

# Colours and markers in a fixed order (blue, orange, aqua, yellow), as in Project 1
COLOURS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
GREY = "#777777"
MARKERS = ["o", "s", "^", "D"]

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#e0e0e0",
    "grid.linewidth": 0.6,
    "lines.linewidth": 1.6,
    "lines.markersize": 4,
    "legend.frameon": False,
})

# Names of the activations as they are written in the logs and figures
ACT_LABEL = {"sigmoid": "Sigmoid", "relu": "ReLU", "leaky_relu": "Leaky ReLU"}


# ---------------------------------------------------------------------------
# Logging: print a line and keep a copy, which is saved in results/
# ---------------------------------------------------------------------------

log_lines: list[str] = []      # the lines of the part that is running now


def log(text: str = "") -> None:
    """
    Print text and keep it for the result file of the part.

    LLM-assisted: Claude, see module docstring.
    """
    print(text)
    log_lines.append(text)


def save_log(filename: str) -> None:
    """
    Write the kept lines to results/filename and start again with an empty list.

    LLM-assisted: Claude, see module docstring.
    """
    RESULT_DIR.mkdir(exist_ok=True)
    (RESULT_DIR / filename).write_text("\n".join(log_lines) + "\n")
    log_lines.clear()


def save_figure(fig: plt.Figure, name: str) -> None:
    """
    Save a figure as figures/name.pdf and close it.

    LLM-assisted: Claude, see module docstring.
    """
    FIGURE_DIR.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / f"{name}.pdf")
    plt.close(fig)


def save_figure_tight(fig: plt.Figure, name: str) -> None:
    """
    Save a figure as figures/name.pdf, cut tightly around its content, and close
    it. Used for the figures with a colour bar, where tight_layout does not work.

    LLM-assisted: Claude, see module docstring.
    """
    FIGURE_DIR.mkdir(exist_ok=True)
    fig.savefig(FIGURE_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# The Runge data and small helpers for the regression parts
# ---------------------------------------------------------------------------

def runge_data(seed: int = SEED) -> dict[str, np.ndarray]:
    """
    The Project 1 data for one seed:
    - x_train_full, y_train_full: the 80 training points of Project 1 (the
                                  hyperparameters are chosen by cross-validation
                                  on these, see b_folds)
    - x_test, y_test:             the 20 test points of Project 1
    The arrays are the raw values, not standardised.

    LLM-assisted: Claude, see module docstring.
    """
    x_train_full, x_test, y_train_full, y_test = split_data(N_MAIN, SIGMA_MAIN, seed)
    return {"x_train_full": x_train_full, "x_test": x_test, "y_train_full": y_train_full, "y_test": y_test}


def standardise(x: np.ndarray, x_fit: np.ndarray) -> np.ndarray:
    """
    Standardise x with the mean and standard deviation of x_fit (the points the
    network is trained on), and return it as a column vector of shape (N, 1),
    which is the input format of the network (one row per sample).

    LLM-assisted: Claude, see module docstring.
    """
    return ((x - x_fit.mean()) / x_fit.std()).reshape(-1, 1)


def regression_network(hidden: list[int], activation: str = "sigmoid", seed: int = SEED) -> NeuralNetwork:
    """
    Network for the Runge data: one input (x), the given hidden layers, all with
    the given activation, and one linear output node, with the MSE as cost.
    Example: hidden = [50, 50] is two hidden layers of 50 nodes.

    LLM-assisted: Claude, see module docstring.
    """
    layer_sizes = hidden + [1]
    activations = [activation] * len(hidden) + ["linear"]
    return NeuralNetwork(1, layer_sizes, activations, "mse", seed=seed)


def network_mse(net: NeuralNetwork, X: np.ndarray, y: np.ndarray) -> float:
    """
    MSE of the network on the inputs X (column vector) and targets y.

    LLM-assisted: Claude, see module docstring.
    """
    return mse(y, net.predict(X).ravel())


def ols_mse(x_fit: np.ndarray, y_fit: np.ndarray, x_eval: np.ndarray, y_eval: np.ndarray,
            degree: int = DEGREE_OLS) -> float:
    """
    MSE of OLS with scaling from Project 1 (common.fit_ols), fitted on
    (x_fit, y_fit) and evaluated on (x_eval, y_eval).

    LLM-assisted: Claude, see module docstring.
    """
    scaler, theta = fit_ols(x_fit, y_fit, degree)
    return mse(y_eval, scaler.predict(design_matrix(x_eval, degree), theta))


def label(hidden: list[int]) -> str:
    """
    Hidden layers as text for the logs, e.g. [50, 50] -> "50 x 50".

    LLM-assisted: Claude, see module docstring.
    """
    if not hidden:
        return "none"
    return " x ".join(str(h) for h in hidden)


# ---------------------------------------------------------------------------
# Part b: the network against OLS on the Runge data; learning rates
# ---------------------------------------------------------------------------

EPOCHS_B = 1000                        # the number of epochs used in parts c and d
EPOCH_GRID_B = [150, 300, 500, 1000, 2000, 3000, 10000, 20000]   # numbers of epochs tried in part b
BATCH_B = 16                           # minibatch size for SGD
GAMMAS_B = np.logspace(-4, 0, 9)       # learning rates 1e-4, 3.2e-4, ..., 1
K_B = 5                                # folds in the cross-validation of part b
# The three methods: (name in the report, update rule in optim.py, minibatch size).
# Minibatch size None means plain gradient descent with all the data in every step.
METHODS_B = [("GD", "plain", None), ("SGD + RMSprop", "rmsprop", BATCH_B), ("SGD + Adam", "adam", BATCH_B)]
ARCHITECTURES_B = [[50], [100], [50, 50], [100, 100]]


def b_folds(data: dict) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    The K_B folds of the 80 training points: a list of (training indices,
    validation indices), shuffled with the seed. Every point is a validation
    point exactly once. The test points are not used.

    LLM-assisted: Claude, see module docstring.
    """
    return list(KFold(n_splits=K_B, shuffle=True, random_state=SEED).split(data["x_train_full"]))


def b_cross_validate(data: dict, folds: list, hidden: list[int], method: str, gamma: float, n_epochs: int,
                     batch: int | None, train_too: bool = False, activation: str = "sigmoid") -> np.ndarray:
    """
    Train one network per fold for n_epochs and record the validation MSE (and,
    if train_too, the training MSE) after every epoch. The input is
    standardised with the training part of each fold only.
    Returns an array of shape (K_B, n_epochs) or (K_B, n_epochs, 2); NaN after
    a run diverged.

    LLM-assisted: Claude, see module docstring.
    """
    x, y = data["x_train_full"], data["y_train_full"]
    out = np.full((len(folds), n_epochs, 2) if train_too else (len(folds), n_epochs), np.nan)
    for k, (tr, va) in enumerate(folds):
        X_tr = standardise(x[tr], x[tr])
        X_va = standardise(x[va], x[tr])

        # train() calls this after every epoch and keeps what it returns
        def record(net: NeuralNetwork):
            if train_too:
                return network_mse(net, X_tr, y[tr]), network_mse(net, X_va, y[va])
            return network_mse(net, X_va, y[va])

        net = regression_network(hidden, activation)
        hist = np.array(train(net, X_tr, y[tr].reshape(-1, 1), method, gamma, n_epochs, batch_size=batch,
                              seed=SEED, record=record)["history"])
        out[k, :len(hist)] = hist
    return out


def b_ols_cv(data: dict, folds: list) -> tuple[float, float]:
    """
    CV MSE and its standard error for OLS of degree DEGREE_OLS on the same folds.

    LLM-assisted: Claude, see module docstring.
    """
    x, y = data["x_train_full"], data["y_train_full"]
    errors = np.array([ols_mse(x[tr], y[tr], x[va], y[va]) for tr, va in folds])
    return errors.mean(), errors.std(ddof=1) / np.sqrt(len(errors))


def one_se_choice(mean: np.ndarray, se: np.ndarray, cost: np.ndarray,
                  allowed: np.ndarray | None = None) -> tuple[int, ...]:
    """
    One-standard-error rule towards the cheapest choice: among the cells whose
    CV MSE is at most the lowest CV MSE plus its standard error, take the one
    with the lowest cost; among equal costs, the one with the lowest CV MSE.
    If allowed is given, only cells where it is True can be chosen.
    Returns the index of the chosen cell.

    LLM-assisted: Claude, see module docstring.
    """
    best = np.unravel_index(np.nanargmin(mean), mean.shape)
    within = mean <= mean[best] + se[best]                 # False where mean is NaN
    if allowed is not None:
        within = within & allowed
    candidates = [idx for idx in np.ndindex(mean.shape) if within[idx]]
    return min(candidates, key=lambda idx: (cost[idx], mean[idx]))


def b_learning_rates(data: dict, folds: list) -> dict[str, tuple[float, int]]:
    """
    5-fold CV MSE for every learning rate in GAMMAS_B and every number of epochs
    in EPOCH_GRID_B, for each method, with one hidden layer of 50 sigmoid nodes
    (one run of max(EPOCH_GRID_B) epochs per fold, read off along the way).
    The choice per method: the one-standard-error rule towards the fewest
    epochs. Returns {"plain": (gamma, epochs), ...}.

    LLM-assisted: Claude, see module docstring.
    """
    ols_mean, ols_se = b_ols_cv(data, folds)
    log(f"\nLearning rate and number of epochs: one hidden layer of 50 sigmoid nodes, linear output, MSE,")
    log(f"minibatch {BATCH_B} for SGD; {K_B}-fold cross-validation on the 80 training points.")
    log(f"CV MSE +- standard error (std over the folds / sqrt({K_B})).")
    log(f"OLS degree {DEGREE_OLS} on the same folds: CV MSE {ols_mean:.4f} +- {ols_se:.4f}")
    # The simplest model: predict the mean of the training part of each fold for every validation point
    x, y = data["x_train_full"], data["y_train_full"]
    const = np.array([np.mean((y[va] - y[tr].mean()) ** 2) for tr, va in folds])
    log(f"Predicting the mean of the training targets (a constant): CV MSE {const.mean():.4f} +- {const.std(ddof=1) / np.sqrt(K_B):.4f}")
    # OLS fold by fold: a polynomial is unreliable where it must extrapolate beyond the training points of the fold
    for k, (tr, va) in enumerate(folds):
        outside = int(np.sum((x[va] < x[tr].min()) | (x[va] > x[tr].max())))
        log(f"  fold {k + 1}: OLS degree {DEGREE_OLS} validation MSE {ols_mse(x[tr], y[tr], x[va], y[va]):.4f}, "
            f"training x in [{x[tr].min():.3f}, {x[tr].max():.3f}], validation points outside this range: {outside}")
    log("Choice: one-standard-error rule, the fewest epochs among the cells within one SE of the lowest,")
    log("where also the next number of epochs is within one SE (a stable setting, not a lucky moment of an unstable run).")

    cols = [e - 1 for e in EPOCH_GRID_B]                   # epoch e is entry e-1 of the history
    epochs_cost = np.tile(np.array(EPOCH_GRID_B, dtype=float), (len(GAMMAS_B), 1))
    chosen, grids = {}, {}
    # The grid takes about 10 minutes; it is saved in results/part_b_grid.npz and read from there next time
    cache = RESULT_DIR / "part_b_grid.npz"
    cached = dict(np.load(cache)) if cache.exists() else None
    if cached is not None:
        log(f"(grid read from {cache}; delete the file to recompute)")
    to_save = {}
    for name, method, batch in METHODS_B:
        if cached is not None:
            mean, se = cached[method + "_mean"], cached[method + "_se"]
        else:
            mean = np.full((len(GAMMAS_B), len(EPOCH_GRID_B)), np.nan)
            se = np.full_like(mean, np.nan)
            for i, gamma in enumerate(GAMMAS_B):
                per_fold = b_cross_validate(data, folds, [50], method, gamma, max(EPOCH_GRID_B), batch)[:, cols]
                ok = np.all(np.isfinite(per_fold), axis=0)       # a cell counts only if no fold diverged
                mean[i] = np.where(ok, per_fold.mean(axis=0), np.nan)
                se[i] = np.where(ok, per_fold.std(axis=0, ddof=1) / np.sqrt(K_B), np.nan)
        to_save[method + "_mean"], to_save[method + "_se"] = mean, se
        grids[name] = mean

        log(f"\n  {name}: CV MSE (rows gamma, columns epochs)")
        log("  gamma    " + "".join(f"{e:>10d}" for e in EPOCH_GRID_B))
        for i, gamma in enumerate(GAMMAS_B):
            row = ""
            for v in mean[i]:
                if not np.isfinite(v):
                    row += f"{'diverged':>10}"
                elif v >= 1:
                    row += f"{v:10.1e}"
                else:
                    row += f"{v:10.4f}"
            log(f"  {gamma:7.1e}  " + row)
        ib, jb = np.unravel_index(np.nanargmin(mean), mean.shape)
        log(f"  lowest: gamma = {GAMMAS_B[ib]:.1e}, {EPOCH_GRID_B[jb]} epochs, CV MSE {mean[ib, jb]:.4f} +- {se[ib, jb]:.4f}")
        # stable: the CV MSE one step further in epochs is also within one SE of the lowest (last column: no check)
        threshold = mean[ib, jb] + se[ib, jb]
        stable = np.ones_like(mean, dtype=bool)
        stable[:, :-1] = mean[:, 1:] <= threshold
        i, j = one_se_choice(mean, se, epochs_cost, allowed=stable)
        chosen[method] = (float(GAMMAS_B[i]), EPOCH_GRID_B[j])
        log(f"  chosen: gamma = {GAMMAS_B[i]:.1e}, {EPOCH_GRID_B[j]} epochs, CV MSE {mean[i, j]:.4f} +- {se[i, j]:.4f}")

    # Figure: one heat map per method, rows gamma, columns epochs; the chosen cell framed.
    # Same style as the heat maps of part c: logarithmic colour scale, light = low MSE,
    # numbers in units of 1e-3; values above 1 (GD at gamma = 1) are capped in the colour.
    norm = LogNorm(vmin=5e-3, vmax=1.0)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    for ax, (name, method, _) in zip(axes, METHODS_B):
        grid = grids[name]
        im = ax.imshow(np.minimum(grid, 1.0), cmap="Blues", norm=norm, origin="lower", aspect="auto")
        for i in range(len(GAMMAS_B)):
            for j in range(len(EPOCH_GRID_B)):
                v = grid[i, j]
                if not np.isfinite(v):
                    text, colour = "div.", "black"
                else:
                    text = f"{v * 1e3:.1f}" if v < 1 else f"{v:.0e}"
                    colour = "white" if norm(min(v, 1.0)) > 0.6 else "black"
                ax.text(j, i, text, ha="center", va="center", fontsize=7, color=colour)
        gamma, epochs = chosen[method]
        i, j = int(np.argmin(np.abs(GAMMAS_B - gamma))), EPOCH_GRID_B.index(epochs)
        ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="#E00000", lw=2))
        ax.set(xticks=range(len(EPOCH_GRID_B)), xlabel="Epochs", title=name)
        ax.set_xticklabels(EPOCH_GRID_B, fontsize=7)
        ax.grid(False)
    axes[0].set(yticks=range(len(GAMMAS_B)), yticklabels=[f"{g:.0e}" for g in GAMMAS_B], ylabel=r"Learning rate $\gamma$")
    fig.colorbar(im, ax=axes, label=rf"{K_B}-fold CV MSE (numbers: $\times 10^{{-3}}$)", shrink=0.9)
    save_figure_tight(fig, "b_learning_rates")
    if cached is None:
        RESULT_DIR.mkdir(exist_ok=True)
        np.savez(cache, **to_save)
    return chosen


def b_training_curves(data: dict, folds: list, chosen: dict[str, tuple[float, int]]) -> None:
    """
    Training and validation MSE after every epoch, averaged over the folds, for
    each method at its chosen learning rate (one hidden layer of 50 sigmoid
    nodes), up to max(EPOCH_GRID_B) epochs.

    LLM-assisted: Claude, see module docstring.
    """
    n_epochs = max(EPOCH_GRID_B)
    marks = [10, 100, 1000, 3000, 10000, 20000]
    fig, ax = plt.subplots(figsize=(5.5, 4.6))
    log(f"\nTraining curves at the chosen learning rate, mean over the {K_B} folds "
        f"(MSE after " + " / ".join(map(str, marks)) + " epochs, train | validation)")
    for i, (name, method, batch) in enumerate(METHODS_B):
        gamma = chosen[method][0]
        hist = b_cross_validate(data, folds, [50], method, gamma, n_epochs, batch, train_too=True).mean(axis=0)
        epochs = np.arange(1, n_epochs + 1)
        ax.plot(epochs, hist[:, 0], color=COLOURS[i], lw=1.2, label=f"{name}, training")
        light = 0.5 * np.array(matplotlib.colors.to_rgb(COLOURS[i])) + 0.5     # the same colour, mixed with white
        ax.plot(epochs, hist[:, 1], color=light, lw=1.2, ls="--", label=f"{name}, validation")
        log(f"  {name:14s} gamma = {gamma:.0e}: " + "  ".join(f"{hist[e - 1, 0]:.2e} | {hist[e - 1, 1]:.2e}" for e in marks))
    ax.axhline(SIGMA_MAIN**2, color=GREY, ls=":", lw=1, label=r"$\sigma^2$")
    ax.set(xscale="log", yscale="log", xlabel="Epoch", ylabel=f"MSE (mean over {K_B} folds)")
    ax.legend(fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    save_figure(fig, "b_training_curves")


def b_architectures(data: dict, folds: list, chosen: dict[str, tuple[float, int]]) -> tuple[NeuralNetwork, str]:
    """
    One and two hidden layers of 50 and 100 sigmoid nodes, with SGD + Adam at
    its chosen learning rate and number of epochs: 5-fold CV MSE against OLS
    of degree DEGREE_OLS on the same folds. The choice: the one-standard-error
    rule towards the fewest parameters. That network is trained on all 80
    training points and tested once against OLS. Returns the network and its
    description.

    LLM-assisted: Claude, see module docstring.
    """
    name, method, batch = METHODS_B[2]                     # SGD + Adam
    gamma, epochs = chosen[method]
    ols_mean, ols_se = b_ols_cv(data, folds)
    log(f"\nArchitectures: {K_B}-fold CV MSE +- standard error, {name}, gamma = {gamma:.0e}, {epochs} epochs")
    log(f"  OLS degree {DEGREE_OLS}: {ols_mean:.4f} +- {ols_se:.4f}")
    log("  hidden     parameters        CV MSE")
    mean = np.full(len(ARCHITECTURES_B), np.nan)
    se = np.full_like(mean, np.nan)
    n_params = np.zeros_like(mean)
    for a, hidden in enumerate(ARCHITECTURES_B):
        sizes = [1, *hidden, 1]
        n_params[a] = sum(n_in * n_out + n_out for n_in, n_out in zip(sizes[:-1], sizes[1:]))  # weights + biases
        last = b_cross_validate(data, folds, hidden, method, gamma, epochs, batch)[:, -1]       # after the last epoch
        if np.all(np.isfinite(last)):
            mean[a], se[a] = last.mean(), last.std(ddof=1) / np.sqrt(K_B)
        log(f"  {label(hidden):10s} {int(n_params[a]):10d}   {mean[a]:.4f} +- {se[a]:.4f}")

    log(f"  lowest: hidden {label(ARCHITECTURES_B[int(np.nanargmin(mean))])}, CV MSE {np.nanmin(mean):.4f}")
    (a,) = one_se_choice(mean, se, n_params)
    hidden = ARCHITECTURES_B[a]
    description = f"hidden {label(hidden)}, {name}"
    log(f"  chosen (one-standard-error rule, fewest parameters): hidden {label(hidden)}, CV MSE {mean[a]:.4f} +- {se[a]:.4f}")

    # The chosen network, trained on all 80 points and tested once
    X_full = standardise(data["x_train_full"], data["x_train_full"])
    X_te = standardise(data["x_test"], data["x_train_full"])
    net = regression_network(hidden)
    train(net, X_full, data["y_train_full"].reshape(-1, 1), method, gamma, epochs, batch_size=batch, seed=SEED)
    ols_test = ols_mse(data["x_train_full"], data["y_train_full"], data["x_test"], data["y_test"])
    # standard error of a test MSE: std of the squared errors / sqrt(20) (lecture notes Eq. 2.24)
    sq_net = (net.predict(X_te).ravel() - data["y_test"]) ** 2
    scaler, theta = fit_ols(data["x_train_full"], data["y_train_full"], DEGREE_OLS)
    sq_ols = (scaler.predict(design_matrix(data["x_test"], DEGREE_OLS), theta) - data["y_test"]) ** 2
    n_te = len(data["y_test"])
    log(f"\nTest set ({n_te} points), used once; trained on all 80 training points "
        f"(training x in [{data['x_train_full'].min():.3f}, {data['x_train_full'].max():.3f}])")
    log(f"  network {description} (gamma = {gamma:.0e}, {epochs} epochs): test MSE {sq_net.mean():.4f} "
        f"+- {sq_net.std(ddof=1) / np.sqrt(n_te):.4f}")
    log(f"  OLS degree {DEGREE_OLS}: test MSE {sq_ols.mean():.4f} +- {sq_ols.std(ddof=1) / np.sqrt(n_te):.4f}  "
        f"(check: {ols_test:.4f})")
    log(f"  test points with |x| < 0.2 (around the peak): {int(np.sum(np.abs(data['x_test']) < 0.2))} of {n_te}")
    return net, description


def b_fits(data: dict, net: NeuralNetwork, description: str) -> None:
    """
    Figure: the data, Runge's function, OLS of degree DEGREE_OLS and the chosen
    network, over [-1, 1]. The test points are drawn in red, on top.

    LLM-assisted: Claude, see module docstring.
    """
    x = np.linspace(-1, 1, 400)
    X_plot = standardise(x, data["x_train_full"])
    scaler, theta = fit_ols(data["x_train_full"], data["y_train_full"], DEGREE_OLS)

    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.scatter(data["x_train_full"], data["y_train_full"], s=10, color=GREY, alpha=0.6, label="Training data")
    ax.plot(x, runge(x), color="k", lw=1, label="Runge's function")
    ax.plot(x, scaler.predict(design_matrix(x, DEGREE_OLS), theta), color=COLOURS[0], label=f"OLS, degree {DEGREE_OLS}")
    ax.plot(x, net.predict(X_plot).ravel(), color=COLOURS[1], ls="--", label=f"Network, {description}")
    ax.scatter(data["x_test"], data["y_test"], s=22, color="#E00000", edgecolors="k", lw=0.6, zorder=5,
               label="Test data")
    ax.set(xlabel="$x$", ylabel="$y$", ylim=(-0.4, 1.3))
    ax.legend(fontsize=7.5, loc="upper left", framealpha=0.9)
    save_figure(fig, "b_fits")


def part_b() -> None:
    """
    Part b: learning rate and number of epochs for plain GD, SGD + RMSprop and
    SGD + Adam, and one and two hidden layers of 50 and 100 sigmoid nodes, all
    chosen by 5-fold cross-validation on the 80 training points; the chosen
    network against OLS on the test set.

    LLM-assisted: Claude, see module docstring.
    """
    log("=" * 72)
    log("Part b) Feed-forward network against OLS for the Runge function")
    log("=" * 72)
    log(f"Data: n = {N_MAIN}, sigma = {SIGMA_MAIN}, seed {SEED}: 80 training points ({K_B}-fold CV) / 20 test points.")
    log("Input: x only (one feature), standardised with the training part of each fold. Output: one linear node.")
    log("Weights ~ N(0, 1/n_in) for sigmoid layers (lecture notes Sec. 8.10/8.13), biases 0.01.")
    data = runge_data(SEED)
    folds = b_folds(data)
    chosen = b_learning_rates(data, folds)
    b_training_curves(data, folds, chosen)
    net, description = b_architectures(data, folds, chosen)
    b_fits(data, net, description)
    log(f"\nFigures saved in {FIGURE_DIR}/")
    save_log("part_b.txt")


# ---------------------------------------------------------------------------
# Part c: activation functions, depth and width
# ---------------------------------------------------------------------------

ACTIVATIONS_C = ["sigmoid", "relu", "leaky_relu"]
LAYERS_C = [1, 2, 3, 5]                 # numbers of hidden layers
NODES_C = [5, 10, 25, 50, 100]          # numbers of nodes in each hidden layer
GAMMA_C = 1e-3                          # Adam's standard learning rate (Kingma and Ba), the same for all networks


def c_grid() -> dict[str, np.ndarray]:
    """
    Training and validation MSE for every activation, number of hidden layers
    and number of nodes per layer (the same number in every hidden layer), with
    SGD + Adam (gamma = GAMMA_C, minibatch BATCH_B, EPOCHS_B epochs), by
    K_B-fold cross-validation on the 80 training points of seed SEED (the folds
    of part b).

    Returns {"train", "val", "val_se", "ols_val", "ols_se"}, where val[a, l, n]
    is the CV MSE (mean over the folds) of activation a, LAYERS_C[l] layers and
    NODES_C[n] nodes, val_se its standard error and train the mean training MSE.
    The result is saved in results/part_c_grid.npz, since the grid takes some
    minutes, and read from there the next time.

    LLM-assisted: Claude, see module docstring.
    """
    cache = RESULT_DIR / "part_c_grid.npz"
    if cache.exists():
        log(f"(grid read from {cache}; delete the file to recompute)")
        return dict(np.load(cache))

    data = runge_data(SEED)
    folds = b_folds(data)
    x, y = data["x_train_full"], data["y_train_full"]
    shape = (len(ACTIVATIONS_C), len(LAYERS_C), len(NODES_C), len(folds))
    train_mse = np.full(shape, np.nan)
    val_mse = np.full(shape, np.nan)
    for k, (tr, va) in enumerate(folds):
        X_tr = standardise(x[tr], x[tr])
        X_va = standardise(x[va], x[tr])
        for i_act, act in enumerate(ACTIVATIONS_C):
            for i_layers, n_layers in enumerate(LAYERS_C):
                for i_nodes, n_nodes in enumerate(NODES_C):
                    net = regression_network([n_nodes] * n_layers, act, seed=SEED)
                    result = train(net, X_tr, y[tr].reshape(-1, 1), "adam", GAMMA_C, EPOCHS_B, batch_size=BATCH_B,
                                   seed=SEED)
                    if not result["diverged"]:
                        train_mse[i_act, i_layers, i_nodes, k] = network_mse(net, X_tr, y[tr])
                        val_mse[i_act, i_layers, i_nodes, k] = network_mse(net, X_va, y[va])

    ols_mean, ols_se = b_ols_cv(data, folds)        # OLS of degree DEGREE_OLS on the same folds
    out = {"train": train_mse.mean(axis=3), "val": val_mse.mean(axis=3),
           "val_se": val_mse.std(axis=3, ddof=1) / np.sqrt(len(folds)),
           "ols_val": ols_mean, "ols_se": ols_se}
    RESULT_DIR.mkdir(exist_ok=True)
    np.savez(cache, **out)
    return out


def c_heatmaps(grid: dict[str, np.ndarray]) -> None:
    """
    Log the grids of part c, and draw heat maps of the median validation MSE
    against layers and nodes, one panel per activation, on a common logarithmic
    colour scale.

    LLM-assisted: Claude, see module docstring.
    """
    val = grid["val"]
    log(f"\n{K_B}-fold CV MSE (rows: hidden layers, columns: nodes per layer)")
    data = runge_data(SEED)
    ols_mean, ols_se = b_ols_cv(data, b_folds(data))
    log(f"OLS degree {DEGREE_OLS} on the same folds: CV MSE {ols_mean:.3e} +- {ols_se:.1e}")
    for a, act in enumerate(ACTIVATIONS_C):
        log(f"  {ACT_LABEL[act]}")
        log("  layers " + "".join(f"{n:>11d}" for n in NODES_C))
        for l, n_layers in enumerate(LAYERS_C):
            log(f"  {n_layers:6d} " + "".join(f"{v:11.3e}" for v in val[a, l]))
        # row and column of the lowest value in this activation's grid
        l_best, n_best = np.unravel_index(np.nanargmin(val[a]), val[a].shape)
        log(f"  best: {LAYERS_C[l_best]} layer(s) of {NODES_C[n_best]} nodes, {val[a, l_best, n_best]:.3e}")

    log(f"\nStandard error of the CV MSE (std over the {K_B} folds / sqrt({K_B}))")
    for a, act in enumerate(ACTIVATIONS_C):
        log(f"  {ACT_LABEL[act]}")
        log("  layers " + "".join(f"{n:>11d}" for n in NODES_C))
        for l, n_layers in enumerate(LAYERS_C):
            log(f"  {n_layers:6d} " + "".join(f"{v:11.1e}" for v in grid["val_se"][a, l]))

    log(f"\nTraining MSE, mean over the {K_B} folds (same runs)")
    for a, act in enumerate(ACTIVATIONS_C):
        log(f"  {ACT_LABEL[act]}")
        log("  layers " + "".join(f"{n:>11d}" for n in NODES_C))
        for l, n_layers in enumerate(LAYERS_C):
            log(f"  {n_layers:6d} " + "".join(f"{v:11.3e}" for v in grid["train"][a, l]))

    # Heat maps. LogNorm: the colour scale is logarithmic in the MSE, the same for all panels.
    norm = LogNorm(vmin=np.nanmin(val), vmax=np.nanmax(val))
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for a, (act, ax) in enumerate(zip(ACTIVATIONS_C, axes)):
        im = ax.imshow(val[a], cmap="Blues", norm=norm, aspect="auto")   # light = low MSE, dark = high
        for l in range(len(LAYERS_C)):
            for n in range(len(NODES_C)):
                v = val[a, l, n]
                # the MSE in units of 1e-3 in each cell; white text on dark cells
                ax.text(n, l, f"{v * 1e3:.1f}", ha="center", va="center", fontsize=8,
                        color="white" if norm(v) > 0.6 else "black")
        ax.set(xticks=range(len(NODES_C)), xticklabels=NODES_C, yticks=range(len(LAYERS_C)), yticklabels=LAYERS_C,
               xlabel="Nodes per hidden layer", title=ACT_LABEL[act])
        ax.grid(False)
    axes[0].set_ylabel("Hidden layers")
    fig.colorbar(im, ax=axes, label=rf"{K_B}-fold CV MSE (numbers: $\times 10^{{-3}}$)", shrink=0.9)
    save_figure_tight(fig, "c_heatmaps")


def c_overfitting(grid: dict[str, np.ndarray]) -> None:
    """
    Training and validation MSE against the number of hidden layers (50 nodes
    per layer), for each activation: does the gap between them grow with the
    number of parameters?

    LLM-assisted: Claude, see module docstring.
    """
    n50 = NODES_C.index(50)                    # the column with 50 nodes per layer
    log(f"\nTraining | CV MSE against depth, 50 nodes per layer (means over the {K_B} folds)")
    log("layers  parameters" + "".join(f"{ACT_LABEL[a]:>24s}" for a in ACTIVATIONS_C))
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for a, act in enumerate(ACTIVATIONS_C):
        ax.plot(LAYERS_C, grid["train"][a, :, n50], marker=MARKERS[a], color=COLOURS[a], ls="--", lw=1.2,
                label=f"{ACT_LABEL[act]}, training")
        ax.plot(LAYERS_C, grid["val"][a, :, n50], marker=MARKERS[a], color=COLOURS[a],
                label=f"{ACT_LABEL[act]}, CV")
    for l, n_layers in enumerate(LAYERS_C):
        n_par = sum(W.size + b.size for W, b in regression_network([50] * n_layers).layers)
        row = ""
        for a in range(len(ACTIVATIONS_C)):
            row += f"   {grid['train'][a, l, n50]:.2e} | {grid['val'][a, l, n50]:.2e}"
        log(f"{n_layers:6d}  {n_par:10d}" + row)
    ax.axhline(SIGMA_MAIN**2, color=GREY, ls=":", lw=1, label=r"$\sigma^2$")
    ax.set(xticks=LAYERS_C, xlabel="Hidden layers (50 nodes each)", ylabel=f"MSE (mean over {K_B} folds)", yscale="log")
    ax.legend(fontsize=7, ncol=2)
    save_figure(fig, "c_overfitting")


def c_gradient_norms() -> None:
    """
    Typical size of the weight gradient in every layer of a network with five
    hidden layers of 50 nodes, at initialisation and after 100 epochs, for each
    activation (the vanishing gradient of lecture notes Sec. 8.9, Fig. 8.14).
    The size is the root mean square over the weights of the layer, not the
    norm as in Fig. 8.14: the first and the last layer have 50 weights and the
    others 2500, and the norm grows with the number of weights.

    LLM-assisted: Claude, see module docstring.
    """
    data = runge_data(SEED)
    X_tr = standardise(data["x_train_full"], data["x_train_full"])
    y_tr = data["y_train_full"].reshape(-1, 1)
    log("\nRMS of dC/dW over the weights of each layer, five hidden layers of 50 nodes (layer 1 = first hidden, 6 = output)")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for a, act in enumerate(ACTIVATIONS_C):
        net = regression_network([50] * 5, act, seed=SEED)
        for ax, when in zip(axes, ["at initialisation", "after 100 epochs"]):
            if when == "after 100 epochs":
                # the same network, now trained for 100 epochs
                train(net, X_tr, y_tr, "adam", GAMMA_C, 100, batch_size=BATCH_B, seed=SEED)
            # root mean square of the weight gradient of each layer
            norms = [np.sqrt(np.mean(dW**2)) for dW, _ in net.compute_gradient(X_tr, y_tr)]
            ax.plot(range(1, 7), norms, marker=MARKERS[a], color=COLOURS[a], label=ACT_LABEL[act])
            ax.set(title=when, xlabel="Layer", yscale="log")
            log(f"  {ACT_LABEL[act]:11s} {when:18s}: " + "  ".join(f"{v:.1e}" for v in norms)
                + f"   (first / output: {norms[0] / norms[-1]:.1e})")
    axes[0].set_ylabel(r"RMS of $\partial C / \partial W^l$ per weight")
    axes[0].legend()
    save_figure(fig, "c_gradient_norms")


def c_checks() -> None:
    """
    Does the sigmoid network overfit if it is trained longer? Five hidden
    layers of 50 sigmoid nodes, 5000 epochs instead of 1000, training and CV
    MSE as means over the K_B folds.

    LLM-assisted: Claude, see module docstring.
    """
    data = runge_data(SEED)
    hist = b_cross_validate(data, b_folds(data), [50] * 5, "adam", GAMMA_C, 5000, BATCH_B,
                            train_too=True, activation="sigmoid").mean(axis=0)
    log(f"\nSigmoid, five hidden layers of 50 nodes, trained longer (mean over the {K_B} folds, train | CV MSE)")
    for epochs in (1000, 5000):
        log(f"  {epochs:5d} epochs: {hist[epochs - 1, 0]:.2e} | {hist[epochs - 1, 1]:.2e}")


def part_c() -> None:
    """
    Part c: sigmoid, ReLU and Leaky ReLU in the hidden layers, as functions of
    the number of hidden layers and nodes; overfitting; gradient sizes per
    layer; checks for the discussion.

    LLM-assisted: Claude, see module docstring.
    """
    log("=" * 72)
    log("Part c) Activation functions, depth and width")
    log("=" * 72)
    log(f"Runge data as in part b ({K_B}-fold CV on the 80 training points), SGD + Adam, gamma = {GAMMA_C}, "
        f"minibatch {BATCH_B}, {EPOCHS_B} epochs.")
    log("Weights ~ N(0, 1/n_in) for sigmoid and N(0, 2/n_in) for ReLU and Leaky ReLU (He), biases 0.01.")
    grid = c_grid()
    c_heatmaps(grid)
    c_overfitting(grid)
    c_gradient_norms()
    c_checks()
    log(f"\nFigures saved in {FIGURE_DIR}/")
    save_log("part_c.txt")


# ---------------------------------------------------------------------------
# Part d: L2 and L1 penalties, against Ridge and Lasso of Project 1
# ---------------------------------------------------------------------------

HIDDEN_D = [50, 50, 50]      # the ReLU network of part c that overfits: training MSE below sigma^2
ACTIVATION_D = "relu"
LAMBDAS_D = [0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
GAMMAS_D = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
SEEDS_D_TEST = range(42, 62) # the 20 data sets of Project 1, part i
# Project 1, part i (results/part_i.txt): median test MSE over the same 20 data sets, models chosen by 5-fold CV
PROJECT1_TEST = {"OLS": 1.5455e-02, "Ridge": 1.3345e-02, "Lasso": 1.3937e-02}


def d_grid() -> dict[str, np.ndarray]:
    """
    CV MSE (K_B folds of the 80 training points of seed SEED, the folds of part b)
    for both penalties ("l2", "l1"), every lambda and every learning rate,
    SGD + Adam, ReLU network HIDDEN_D. The penalty is lam * sum W^2 or
    lam * sum |W| over the weights of all layers (not the biases).
    Returns {"l2", "l2_se", "l1", "l1_se"}, where grid[i, j] belongs to
    LAMBDAS_D[i] and GAMMAS_D[j]. Saved in results/part_d_grid.npz.

    LLM-assisted: Claude, see module docstring.
    """
    cache = RESULT_DIR / "part_d_grid.npz"
    if cache.exists():
        log(f"(grid read from {cache}; delete the file to recompute)")
        return dict(np.load(cache))

    data = runge_data(SEED)
    folds = b_folds(data)
    x, y = data["x_train_full"], data["y_train_full"]
    out = {}
    for penalty in ["l2", "l1"]:
        val = np.full((len(LAMBDAS_D), len(GAMMAS_D), len(folds)), np.nan)
        for k, (tr, va) in enumerate(folds):
            X_tr = standardise(x[tr], x[tr])
            X_va = standardise(x[va], x[tr])
            for i, lam in enumerate(LAMBDAS_D):
                for j, gamma in enumerate(GAMMAS_D):
                    net = regression_network(HIDDEN_D, ACTIVATION_D, seed=SEED)
                    result = train(net, X_tr, y[tr].reshape(-1, 1), "adam", gamma, EPOCHS_B,
                                   batch_size=BATCH_B, seed=SEED, lam=lam, penalty=penalty)
                    if not result["diverged"]:
                        val[i, j, k] = network_mse(net, X_va, y[va])
        out[penalty] = val.mean(axis=2)                                     # mean over the folds
        out[penalty + "_se"] = val.std(axis=2, ddof=1) / np.sqrt(len(folds))
    RESULT_DIR.mkdir(exist_ok=True)
    np.savez(cache, **out)
    return out


def d_heatmaps(grid: dict[str, np.ndarray]) -> dict[str, tuple[float, float]]:
    """
    Log the grids and draw heat maps of the median validation MSE against
    lambda and gamma for L2 and L1, on a common colour scale. Returns the best
    (lambda, gamma) for each penalty, e.g. {"l2": (0.0, 1e-4), "l1": (1e-6, 1e-4)}.

    LLM-assisted: Claude, see module docstring.
    """
    best = {}
    vmin = min(np.nanmin(grid["l2"]), np.nanmin(grid["l1"]))
    vmax = max(np.nanmax(grid["l2"]), np.nanmax(grid["l1"]))
    norm = LogNorm(vmin=vmin, vmax=vmax)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for penalty, ax, name in zip(["l2", "l1"], axes, ["$L_2$", "$L_1$"]):
        val = grid[penalty]
        log(f"\n{penalty.upper()}: {K_B}-fold CV MSE (rows lambda, columns gamma)")
        log("  lambda  " + "".join(f"{g:>11.0e}" for g in GAMMAS_D))
        for i, lam in enumerate(LAMBDAS_D):
            log(f"  {lam:7.0e} " + "".join(f"{v:11.3e}" for v in val[i]))
        se = grid[penalty + "_se"]
        ib, jb = np.unravel_index(np.nanargmin(val), val.shape)
        log(f"  lowest: lambda = {LAMBDAS_D[ib]:.0e}, gamma = {GAMMAS_D[jb]:.0e}, CV MSE {val[ib, jb]:.3e} +- {se[ib, jb]:.1e}")
        # One-standard-error rule (lecture notes Sec. 3.14): the largest lambda within one
        # standard error of the lowest; cost = minus lambda, so the largest lambda is the cheapest
        cost = -np.tile(np.array(LAMBDAS_D)[:, None], (1, len(GAMMAS_D)))
        i, j = one_se_choice(val, se, cost)
        best[penalty] = (LAMBDAS_D[i], GAMMAS_D[j])
        log(f"  chosen (one-standard-error rule, largest lambda): lambda = {LAMBDAS_D[i]:.0e}, gamma = {GAMMAS_D[j]:.0e}, "
            f"CV MSE {val[i, j]:.3e} +- {se[i, j]:.1e}  (lambda = 0 at its best gamma: {np.nanmin(val[0]):.3e})")

        im = ax.imshow(val, cmap="Blues", norm=norm, aspect="auto")   # light = low MSE, dark = high
        for r in range(len(LAMBDAS_D)):
            for c in range(len(GAMMAS_D)):
                ax.text(c, r, f"{val[r, c] * 1e3:.1f}", ha="center", va="center", fontsize=8,
                        color="white" if norm(val[r, c]) > 0.6 else "black")
        # red square around the chosen cell
        ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="#E00000", lw=2))
        ax.set(xticks=range(len(GAMMAS_D)), xticklabels=[f"{g:.0e}" for g in GAMMAS_D],
               yticks=range(len(LAMBDAS_D)), yticklabels=["0"] + [f"{lam:.0e}" for lam in LAMBDAS_D[1:]],
               xlabel=r"Learning rate $\gamma$", title=f"{name} penalty")
        ax.grid(False)
    axes[0].set_ylabel(r"$\lambda$")
    fig.colorbar(im, ax=axes, label=rf"{K_B}-fold CV MSE (numbers: $\times 10^{{-3}}$)", shrink=0.9)
    save_figure_tight(fig, "d_heatmaps")
    return best


def d_test(grid: dict[str, np.ndarray], best: dict[str, tuple[float, float]]) -> None:
    """
    The network without penalty and with the chosen L2 and L1 penalties on the
    20 data sets of Project 1 (seeds 42-61, 80/20 split): test MSE, against the
    median test MSE of OLS, Ridge and Lasso from Project 1, part i.

    LLM-assisted: Claude, see module docstring.
    """
    gamma0 = GAMMAS_D[int(np.nanargmin(grid["l2"][0]))]   # lowest CV MSE without penalty (row lambda = 0)
    # name -> (lambda, gamma, penalty)
    configs = {"no penalty": (0.0, gamma0, None), "L2": (*best["l2"], "l2"), "L1": (*best["l1"], "l1")}
    test = {name: [] for name in configs}                  # name -> one test MSE per data set
    for seed in SEEDS_D_TEST:
        data = runge_data(seed)
        X_tr = standardise(data["x_train_full"], data["x_train_full"])
        X_te = standardise(data["x_test"], data["x_train_full"])
        for name, (lam, gamma, penalty) in configs.items():
            net = regression_network(HIDDEN_D, ACTIVATION_D, seed=seed)
            train(net, X_tr, data["y_train_full"].reshape(-1, 1), "adam", gamma, EPOCHS_B, batch_size=BATCH_B,
                  seed=seed, lam=lam, penalty=penalty)
            test[name].append(network_mse(net, X_te, data["y_test"]))

    log(f"\nTest MSE on the 20 data sets of Project 1 (seeds {SEEDS_D_TEST[0]}-{SEEDS_D_TEST[-1]}), trained on all 80 points")
    log("method                         lambda   gamma     median   25th-75th percentile")
    for name, (lam, gamma, _) in configs.items():
        t = np.array(test[name])
        log(f"network {ACTIVATION_D} 3x50, {name:10s} {lam:7.0e} {gamma:7.0e}  {np.median(t):.3e}   "
            f"{np.percentile(t, 25):.3e} - {np.percentile(t, 75):.3e}")
    for name, v in PROJECT1_TEST.items():
        log(f"Project 1, {name:5s} (5-fold CV over degree and lambda)          {v:.3e}")

    # The test MSE the true function f itself would get: the mean squared noise
    noise = []
    for seed in SEEDS_D_TEST:
        data = runge_data(seed)
        noise.append(np.mean((data["y_test"] - runge(data["x_test"])) ** 2))
    log(f"Mean squared noise in the 20 test sets (the error of the true function): median {np.median(noise):.3e}")


def part_d() -> None:
    """
    Part d: L2 and L1 penalties on the weights; lambda x gamma grids on
    validation data; the chosen models on the 20 data sets of Project 1 against
    Ridge and Lasso.

    LLM-assisted: Claude, see module docstring.
    """
    log("=" * 72)
    log("Part d) L2 and L1 penalties")
    log("=" * 72)
    log(f"Network: {len(HIDDEN_D)} hidden layers of {HIDDEN_D[0]} {ACTIVATION_D} nodes (overfits in part c), linear output, "
        f"MSE + lambda * sum W^2 (L2) or lambda * sum |W| (L1) over all weights, biases not penalised.")
    log(f"SGD + Adam, minibatch {BATCH_B}, {EPOCHS_B} epochs. L1 gradient: lambda * sign(W), sign(0) = 0.")
    grid = d_grid()
    best = d_heatmaps(grid)
    d_test(grid, best)
    log(f"\nFigures saved in {FIGURE_DIR}/")
    save_log("part_d.txt")


# ---------------------------------------------------------------------------
# Part e: classification of MNIST
# ---------------------------------------------------------------------------

MNIST_FILE = Path(__file__).resolve().parent.parent / "mnist.npz"   # mnist.npz next to the Code folder, see README
EPOCHS_E = 20
BATCH_E = 128
SEED_E = 2026
GAMMAS_E = [1e-4, 3e-4, 1e-3, 3e-3]
LAMBDAS_E = [0.0, 1e-5, 1e-4, 1e-3]
HIDDEN_E = [100]                               # network for the gamma x lambda grid
ARCHITECTURES_E = [[50], [100], [200], [100, 100]]
ACTIVATIONS_E = ["sigmoid", "relu", "leaky_relu"]
SEEDS_E_SPREAD = [2026, 2027, 2028]            # seeds for the run-to-run check


def mnist_data() -> dict[str, np.ndarray]:
    """
    MNIST with the canonical split. 10 000 of the 60 000 training images,
    drawn at random (seed SEED_E), are held out as validation set for all
    choices of hyperparameters; the network is trained on the other 50 000.
    The 10 000 test images are used once, for the final models. Each image is
    flattened to 784 pixel values, which are divided by 255 to lie in [0, 1].

    LLM-assisted: Claude, see module docstring.
    """
    with np.load(MNIST_FILE) as data:
        x = data["x_train"].reshape(60000, -1) / 255.0
        y = data["y_train"].astype(int)
        x_test = data["x_test"].reshape(10000, -1) / 255.0
        y_test = data["y_test"].astype(int)
    order = np.random.default_rng(SEED_E).permutation(60000)     # the 60 000 indices in random order
    train_idx, val_idx = order[:50000], order[50000:]
    return {"x_train": x[train_idx], "y_train": y[train_idx], "x_val": x[val_idx], "y_val": y[val_idx],
            "x_test": x_test, "y_test": y_test}


def mnist_network(hidden: list[int], activation: str = "relu", seed: int = SEED_E) -> NeuralNetwork:
    """
    784 inputs, the given hidden layers, a softmax output layer of 10 nodes and
    the cross entropy. hidden = [] gives logistic regression (no hidden layer).

    LLM-assisted: Claude, see module docstring.
    """
    layer_sizes = hidden + [10]
    activations = [activation] * len(hidden) + ["softmax"]
    return NeuralNetwork(784, layer_sizes, activations, "cross_entropy", seed=seed)


def train_mnist(net: NeuralNetwork, data: dict, gamma: float, lam: float = 0.0, record=None,
                seed: int = SEED_E) -> dict:
    """
    SGD + Adam on the 50 000 training images, EPOCHS_E epochs of minibatches of
    BATCH_E, with the L2 penalty lam * sum W^2 if lam > 0. The seed sets the
    order of the minibatches.

    LLM-assisted: Claude, see module docstring.
    """
    if lam > 0:
        penalty = "l2"
    else:
        penalty = None
    return train(net, data["x_train"], one_hot(data["y_train"], 10), "adam", gamma, EPOCHS_E, batch_size=BATCH_E,
                 seed=seed, lam=lam, penalty=penalty, record=record)


N_VAL_E = 10000                                # validation images


def e_standard_error(acc: np.ndarray) -> np.ndarray:
    """Standard error of an accuracy p on N_VAL_E images, sqrt(p (1 - p) / n) (lecture notes Eq. 2.24)."""
    return np.sqrt(acc * (1 - acc) / N_VAL_E)


def e_choose_penalty(grid: np.ndarray) -> tuple[int, int]:
    """
    One-standard-error rule on the gamma x lambda grid (rows lambda, columns
    gamma): among the cells whose error 1 - accuracy is within one standard
    error of the lowest, the largest lambda; for that lambda the best gamma.

    LLM-assisted: Claude, see module docstring.
    """
    cost = -np.tile(np.array(LAMBDAS_E)[:, None], (1, len(GAMMAS_E)))   # larger lambda = cheaper
    return one_se_choice(1 - grid, e_standard_error(grid), cost)


def e_parameters(hidden: list[int]) -> int:
    """Number of weights and biases of an MNIST network with the given hidden layers."""
    sizes = [784, *hidden, 10]
    return sum(n_in * n_out + n_out for n_in, n_out in zip(sizes[:-1], sizes[1:]))


def e_grids(data: dict) -> dict[str, np.ndarray]:
    """
    Validation accuracy
    1. against gamma and lambda for one hidden layer of 100 ReLU nodes,
    2. against activation and hidden layers at the (gamma, lambda) chosen in 1
       by the one-standard-error rule (largest lambda),
    3. of logistic regression against gamma.
    Saved in results/part_e_grid.npz, since this takes several minutes.

    LLM-assisted: Claude, see module docstring.
    """
    cache = RESULT_DIR / "part_e_grid.npz"
    if cache.exists():
        log(f"(grids read from {cache}; delete the file to recompute)")
        return dict(np.load(cache))

    # 1. learning rate and penalty
    grid = np.full((len(LAMBDAS_E), len(GAMMAS_E)), np.nan)
    for i, lam in enumerate(LAMBDAS_E):
        for j, gamma in enumerate(GAMMAS_E):
            net = mnist_network(HIDDEN_E, "relu")
            if not train_mnist(net, data, gamma, lam)["diverged"]:
                grid[i, j] = accuracy(net.predict(data["x_val"]), data["y_val"])
    i, j = e_choose_penalty(grid)
    lam_best, gamma_best = LAMBDAS_E[i], GAMMAS_E[j]

    # 2. activation and hidden layers
    arch = np.full((len(ACTIVATIONS_E), len(ARCHITECTURES_E)), np.nan)
    for a, act in enumerate(ACTIVATIONS_E):
        for m, hidden in enumerate(ARCHITECTURES_E):
            net = mnist_network(hidden, act)
            if not train_mnist(net, data, gamma_best, lam_best)["diverged"]:
                arch[a, m] = accuracy(net.predict(data["x_val"]), data["y_val"])

    # 3. logistic regression
    logreg = np.full(len(GAMMAS_E), np.nan)
    for j, gamma in enumerate(GAMMAS_E):
        net = mnist_network([])
        if not train_mnist(net, data, gamma)["diverged"]:
            logreg[j] = accuracy(net.predict(data["x_val"]), data["y_val"])

    out = {"grid": grid, "arch": arch, "logreg": logreg, "best": np.array([lam_best, gamma_best])}
    RESULT_DIR.mkdir(exist_ok=True)
    np.savez(cache, **out)
    return out


def e_report_grids(grids: dict) -> tuple[list[int], str, float, float, float]:
    """
    Log the grids, draw the gamma x lambda heat map, and return the chosen
    network (hidden layers, activation, gamma, lambda) and the learning rate of
    logistic regression.

    LLM-assisted: Claude, see module docstring.
    """
    grid, arch, logreg = grids["grid"], grids["arch"], grids["logreg"]
    lam_best, gamma_best = grids["best"]
    log(f"\nValidation accuracy, one hidden layer of {HIDDEN_E[0]} ReLU nodes (rows lambda, columns gamma)")
    log("  lambda  " + "".join(f"{g:>10.0e}" for g in GAMMAS_E))
    for i, lam in enumerate(LAMBDAS_E):
        log(f"  {lam:7.0e} " + "".join(f"{v:10.4f}" for v in grid[i]))
    i_hi, j_hi = np.unravel_index(np.nanargmax(grid), grid.shape)
    se_grid = e_standard_error(grid)
    log(f"  highest: lambda = {LAMBDAS_E[i_hi]:.0e}, gamma = {GAMMAS_E[j_hi]:.0e}, "
        f"{grid[i_hi, j_hi]:.4f} +- {se_grid[i_hi, j_hi]:.4f} (standard error, Eq. 2.24, n = {N_VAL_E})")
    i_ch, j_ch = LAMBDAS_E.index(lam_best), GAMMAS_E.index(gamma_best)
    log(f"  chosen (one-standard-error rule, largest lambda): lambda = {lam_best:.0e}, gamma = {gamma_best:.0e}, "
        f"{grid[i_ch, j_ch]:.4f}")

    log(f"\nValidation accuracy at gamma = {gamma_best:.0e}, lambda = {lam_best:.0e} (rows activation, columns hidden layers)")
    log("  activation  " + "".join(f"{label(h):>11s}" for h in ARCHITECTURES_E))
    for a, act in enumerate(ACTIVATIONS_E):
        log(f"  {ACT_LABEL[act]:10s}  " + "".join(f"{v:11.4f}" for v in arch[a]))
    log("  parameters  " + "".join(f"{e_parameters(h):>11d}" for h in ARCHITECTURES_E))
    a_hi, m_hi = np.unravel_index(np.nanargmax(arch), arch.shape)
    log(f"  highest: {ACT_LABEL[ACTIVATIONS_E[a_hi]]}, hidden layers {label(ARCHITECTURES_E[m_hi])}, "
        f"{arch[a_hi, m_hi]:.4f} +- {e_standard_error(arch[a_hi, m_hi]):.4f}")
    # one-standard-error rule towards the fewest parameters; among equal sizes the highest accuracy
    cost = np.tile(np.array([e_parameters(h) for h in ARCHITECTURES_E], dtype=float), (len(ACTIVATIONS_E), 1))
    a, m = one_se_choice(1 - arch, e_standard_error(arch), cost)
    log(f"  chosen (one-standard-error rule, fewest parameters): {ACT_LABEL[ACTIVATIONS_E[a]]}, "
        f"hidden layers {label(ARCHITECTURES_E[m])}, {arch[a, m]:.4f}")

    log("\nLogistic regression (no hidden layer), validation accuracy against gamma")
    log("  " + "  ".join(f"{g:.0e}: {v:.4f}" for g, v in zip(GAMMAS_E, logreg)))
    gamma_lr = GAMMAS_E[int(np.nanargmax(logreg))]

    # Heat map of the gamma x lambda grid; dark = high accuracy
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    im = ax.imshow(grid, cmap="Blues", aspect="auto")
    for i in range(len(LAMBDAS_E)):
        for j in range(len(GAMMAS_E)):
            # position of the value between the lowest and highest, for the text colour
            frac = (grid[i, j] - np.nanmin(grid)) / (np.nanmax(grid) - np.nanmin(grid))
            ax.text(j, i, f"{100 * grid[i, j]:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if frac > 0.6 else "black")
    i, j = LAMBDAS_E.index(lam_best), GAMMAS_E.index(gamma_best)
    ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="#E00000", lw=2))     # the chosen cell
    ax.set(xticks=range(len(GAMMAS_E)), xticklabels=[f"{g:.0e}" for g in GAMMAS_E], yticks=range(len(LAMBDAS_E)),
           yticklabels=["0"] + [f"{lam:.0e}" for lam in LAMBDAS_E[1:]], xlabel=r"Learning rate $\gamma$",
           ylabel=r"$\lambda$ ($L_2$)", title=f"Validation accuracy (%), {HIDDEN_E[0]} ReLU nodes")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="Validation accuracy")
    save_figure_tight(fig, "e_heatmap")
    return ARCHITECTURES_E[m], ACTIVATIONS_E[a], float(gamma_best), float(lam_best), gamma_lr


def e_seed_spread(data: dict, hidden: list[int], act: str, gamma: float, lam: float) -> None:
    """
    How much does the validation accuracy of the chosen network change if only
    the random parts of the training change (the initial weights and the order
    of the minibatches)? Same data and hyperparameters, seeds SEEDS_E_SPREAD.
    The accuracy is recorded after every epoch, to see how much it jumps from
    one epoch to the next with a constant learning rate.

    LLM-assisted: Claude, see module docstring.
    """
    def record(net: NeuralNetwork) -> float:
        return accuracy(net.predict(data["x_val"]), data["y_val"])

    log(f"\nSame network ({label(hidden)} {ACT_LABEL[act]}), other seeds for initialisation and minibatch order")
    log("  validation accuracy after epoch 19 and 20, and lowest / highest over epochs 11-20")
    for seed in SEEDS_E_SPREAD:
        net = mnist_network(hidden, act, seed=seed)
        hist = np.array(train_mnist(net, data, gamma, lam, record=record, seed=seed)["history"])
        # hist[e - 1] is the accuracy after epoch e
        log(f"  seed {seed}:  epoch 19: {hist[18]:.4f}  epoch 20: {hist[19]:.4f}   "
            f"epochs 11-20: {hist[10:].min():.4f} - {hist[10:].max():.4f}")


def confusion_matrix_k(y_true: np.ndarray, y_pred: np.ndarray, k: int = 10) -> np.ndarray:
    """
    K x K confusion matrix: element (i, j) is the number of samples of true
    class i that were predicted as class j (rows true, columns predicted).

    LLM-assisted: Claude, see module docstring.
    """
    cm = np.zeros((k, k), dtype=int)
    for true, pred in zip(y_true, y_pred):
        cm[true, pred] += 1
    return cm


def e_final(data: dict, hidden: list[int], act: str, gamma: float, lam: float,
            gamma_lr: float) -> dict[str, NeuralNetwork]:
    """
    Train the chosen network and logistic regression (recording the validation
    accuracy after every epoch), and evaluate them once on the test set:
    accuracy with standard error, the confusion matrix of the network (checked
    against scikit-learn), precision and recall for each digit, the most
    frequent confusions, and scikit-learn's LogisticRegression and
    MLPClassifier (same hidden layer) as references. Returns the two trained
    models (for the weight figure).

    LLM-assisted: Claude, see module docstring.
    """
    import warnings
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import confusion_matrix as sk_confusion_matrix
    from sklearn.neural_network import MLPClassifier

    def record(net: NeuralNetwork) -> float:
        return accuracy(net.predict(data["x_val"]), data["y_val"])

    # name -> (network, learning rate, lambda)
    models = {"logistic regression": (mnist_network([]), gamma_lr, 0.0),
              f"network {label(hidden)} {ACT_LABEL[act]}": (mnist_network(hidden, act), gamma, lam)}
    curves, preds = {}, {}           # validation accuracy per epoch, and predicted digits on the test set
    for name, (net, g, l) in models.items():
        t0 = time.perf_counter()
        curves[name] = train_mnist(net, data, g, l, record=record)["history"]
        preds[name] = np.argmax(net.predict(data["x_test"]), axis=1)
        log(f"  trained {name} (gamma = {g:.0e}, lambda = {l:.0e}) in {time.perf_counter() - t0:.0f} s")

    # The scikit-learn references are trained first, so that all the test results come together in the log
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)     # they stop at the iteration limit, as we ask
        t0 = time.perf_counter()
        sk_lr = LogisticRegression(max_iter=200).fit(data["x_train"], data["y_train"])
        time_sk_lr = time.perf_counter() - t0
        t0 = time.perf_counter()
        if act == "sigmoid":
            sk_activation = "logistic"
        else:
            sk_activation = "relu"
        sk_mlp = MLPClassifier(hidden_layer_sizes=tuple(hidden), activation=sk_activation,
                               solver="adam", learning_rate_init=gamma, batch_size=BATCH_E, max_iter=EPOCHS_E,
                               alpha=0.0, random_state=SEED_E).fit(data["x_train"], data["y_train"])
        time_sk_mlp = time.perf_counter() - t0

    n = len(data["y_test"])
    most_frequent = np.bincount(data["y_train"]).argmax()      # the most common digit in the training data
    log(f"\nTest set ({n} images), used once")
    log(f"  {'most frequent digit':32s} accuracy {np.mean(data['y_test'] == most_frequent):.4f}")
    for name, p in preds.items():
        acc = np.mean(p == data["y_test"])
        log(f"  {name:32s} accuracy {acc:.4f} +- {np.sqrt(acc * (1 - acc) / n):.4f}")
    log(f"  {'scikit-learn LogisticRegression':32s} accuracy {sk_lr.score(data['x_test'], data['y_test']):.4f}")
    log(f"  {'scikit-learn MLPClassifier':32s} accuracy {sk_mlp.score(data['x_test'], data['y_test']):.4f}")
    log(f"  (most frequent digit in the training data: {most_frequent}; scikit-learn LogisticRegression: lbfgs, "
        f"200 iterations, default L2 penalty C = 1, {time_sk_lr:.0f} s; MLPClassifier: same hidden layer, Adam, "
        f"learning rate, minibatch size and {EPOCHS_E} epochs as our network, no penalty, {time_sk_mlp:.0f} s)")

    # Confusion matrix of the network, and precision and recall for each digit
    name = list(preds)[1]                       # the network (the second model)
    cm = confusion_matrix_k(data["y_test"], preds[name])
    log(f"\nConfusion matrix of the {name} on the test set (rows true digit, columns predicted)")
    log("  agrees with scikit-learn: " + str(np.array_equal(cm, sk_confusion_matrix(data["y_test"], preds[name]))))
    log("       " + "".join(f"{j:6d}" for j in range(10)))
    for i in range(10):
        log(f"  {i:3d}  " + "".join(f"{cm[i, j]:6d}" for j in range(10)))
    recall = np.diag(cm) / cm.sum(axis=1)       # correct / all images of the digit (row sum)
    precision = np.diag(cm) / cm.sum(axis=0)    # correct / all images predicted as the digit (column sum)
    log("  digit      " + "".join(f"{j:7d}" for j in range(10)))
    log("  precision  " + "".join(f"{v:7.3f}" for v in precision))
    log("  recall     " + "".join(f"{v:7.3f}" for v in recall))
    # The six largest elements off the diagonal: the most frequent confusions
    off = cm.copy()
    np.fill_diagonal(off, 0)
    order = np.argsort(off, axis=None)[::-1][:6]
    log("  most frequent confusions (true -> predicted): " + ", ".join(
        f"{i} -> {j}: {off[i, j]}" for i, j in zip(*np.unravel_index(order, off.shape))))
    cm_lr = confusion_matrix_k(data["y_test"], preds["logistic regression"])
    log("  errors per true digit, logistic regression: " + " ".join(f"{v:4d}" for v in cm_lr.sum(axis=1) - np.diag(cm_lr)))
    log("  errors per true digit, network:             " + " ".join(f"{v:4d}" for v in cm.sum(axis=1) - np.diag(cm)))

    # Figure: the confusion matrix without the diagonal (precision and recall are only logged)
    fig, ax = plt.subplots(figsize=(5.5, 4.6))
    im = ax.imshow(off, cmap="Blues")
    for i in range(10):
        for j in range(10):
            if i != j and off[i, j] > 0:
                ax.text(j, i, str(off[i, j]), ha="center", va="center", fontsize=7,
                        color="white" if off[i, j] > 0.6 * off.max() else "black")
    ax.set(xticks=range(10), yticks=range(10), xlabel="Predicted digit", ylabel="True digit",
           title=f"Test errors, {name} (diagonal removed)")
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.85, label="Number of test images")
    save_figure(fig, "e_confusion")

    # Figure: validation accuracy after every epoch
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for (name_c, c), colour, marker in zip(curves.items(), COLOURS, MARKERS):
        ax.plot(range(1, len(c) + 1), c, marker=marker, color=colour, label=name_c)
    ax.set(xlabel="Epoch", ylabel="Validation accuracy", xticks=range(0, EPOCHS_E + 1, 5))
    ax.legend()
    save_figure(fig, "e_training_curves")

    trained = {}
    for name_m, (net, _, _) in models.items():
        trained[name_m] = net
    return trained


def e_weights(models: dict[str, NeuralNetwork]) -> None:
    """
    Illustration of what logistic regression and the hidden layer learn: the
    weights from the 784 pixels shown as 28 x 28 images. Logistic regression
    has one column of weights per digit (a template); the network has one
    column per hidden node. 20 of the hidden nodes are chosen at random.

    LLM-assisted: Claude, see module docstring.
    """
    W_logreg = models["logistic regression"].layers[0][0]               # (784, 10): one template per digit
    network = [net for name, net in models.items() if name != "logistic regression"][0]
    W_hidden = network.layers[0][0]                                       # (784, nodes): one feature per node
    pick = np.random.default_rng(0).choice(W_hidden.shape[1], 20, replace=False)

    def show(ax: plt.Axes, w: np.ndarray) -> None:
        """One weight column as a 28 x 28 image, red positive and blue negative, on its own colour scale."""
        v = np.abs(w).max()
        ax.imshow(w.reshape(28, 28), cmap="RdBu_r", vmin=-v, vmax=v)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

    fig = plt.figure(figsize=(12, 4.6))
    grid = fig.add_gridspec(3, 10, hspace=0.35, wspace=0.08)
    for k in range(10):                           # top row: the templates of logistic regression
        ax = fig.add_subplot(grid[0, k])
        show(ax, W_logreg[:, k])
        ax.set_title(f"digit {k}", fontsize=8)
        if k == 0:
            ax.set_ylabel("logistic\nregression", fontsize=8)
    for n, j in enumerate(pick):                  # two lower rows: 20 hidden nodes
        ax = fig.add_subplot(grid[1 + n // 10, n % 10])
        show(ax, W_hidden[:, j])
        if n % 10 == 0:
            ax.set_ylabel("hidden\nnodes", fontsize=8)
    fig.suptitle("Weights as 28x28 images (red positive, blue negative). Top: the ten class templates of logistic "
                 f"regression. Bottom: 20 of the {W_hidden.shape[1]} hidden nodes of the network", fontsize=9)
    save_figure_tight(fig, "illustration_mnist_weights")


def part_e() -> None:
    """
    Part e: MNIST with softmax output and cross entropy; logistic regression as
    the baseline; hyperparameters chosen on a validation set; one evaluation on
    the test set with confusion matrix; the weight illustration.

    LLM-assisted: Claude, see module docstring.
    """
    log("=" * 72)
    log("Part e) Classification of MNIST")
    log("=" * 72)
    log("60 000 training images split at random (seed 2026) into 50 000 training / 10 000 validation; "
        "10 000 test images used once at the end.")
    log(f"Pixels scaled to [0, 1]; softmax output with cross entropy; SGD + Adam, minibatch {BATCH_E}, {EPOCHS_E} epochs; "
        "He initialisation for ReLU, N(0, 1/n_in) otherwise.")
    data = mnist_data()
    grids = e_grids(data)
    hidden, act, gamma, lam, gamma_lr = e_report_grids(grids)
    e_seed_spread(data, hidden, act, gamma, lam)
    models = e_final(data, hidden, act, gamma, lam, gamma_lr)
    e_weights(models)
    log(f"\nFigures saved in {FIGURE_DIR}/")
    save_log("part_e.txt")


# ---------------------------------------------------------------------------
# Running the parts from the command line
# ---------------------------------------------------------------------------

PARTS = {"b": part_b, "c": part_c, "d": part_d, "e": part_e}
SLOW_PARTS = {"e": "4 to 8 min with the grids cached in results/, 12 to 25 min without"}


def main() -> None:
    """
    Run the parts named on the command line, all parts with "all", or, without
    arguments, all parts except the slow ones in SLOW_PARTS.

    LLM-assisted: Claude, see module docstring.
    """
    args = [a.lower() for a in sys.argv[1:]]        # e.g. ["b", "e"] for "python main.py b e"
    if args == ["all"]:
        selected = list(PARTS)
    elif args:
        unknown = [a for a in args if a not in PARTS]
        if unknown:
            sys.exit(f"Unknown part(s): {', '.join(unknown)}. Choose from {', '.join(PARTS)} or 'all'.")
        selected = args
    else:
        selected = [p for p in PARTS if p not in SLOW_PARTS]
        for part, note in SLOW_PARTS.items():
            print(f"(part {part} is not run by default: {note}; run it with 'python main.py {part}')")
    for part in selected:
        t0 = time.perf_counter()
        PARTS[part]()
        print(f"(part {part}: {time.perf_counter() - t0:.0f} s)")


if __name__ == "__main__":
    main()
