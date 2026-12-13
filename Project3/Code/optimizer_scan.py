"""Optimizer screening for part c: Adam, RMSProp, AdaGrad and Momentum.

Written by Claude (Anthropic), 2026-11-22, LLM-assisted level 4.
Reconstructs the screening that preceded the 5000-iteration comparison in
long_runs.py, with the learning rates recorded by the student. All four
optimizers get the same budget of 800 iterations; the most promising
candidates are then trained for 5000 iterations in long_runs.py.
Training grid, network and lambda were not recorded; this script
uses the settings of the rest of part c: 20x20 grid, 2x30 tanh network,
seed 1, the common initialization, and lambda=5 for soft constraints.

Measures per run:
  final_train_loss  training objective at the last iteration,
  spikes_gt3x       number of times the loss rose more than 3x between
                    recorded points (every 20 iterations),
  validation_cost   PDE MSE + 5*(IC+BC MSE) on the 41x41 midpoint grid,
                    the same measure as results/c_optimizer_validation.csv.
Results and loss traces are cached in cache/optimizer_scan/ and reused when
the settings match.
Output: results/c_optimizer_scan.csv and figures/c_optimizer_scan.pdf
(training loss against iteration; rows hard/soft, one column per optimizer).
Revised by Claude (Anthropic), 2026-11-29: the collocation layout (POINTS_ID) is part
of the cache settings; a screening scan, so one seed (SEED) only.
"""
# Explanatory comments for beginners added by Claude (Anthropic), 2026-12-13.
# The code itself is unchanged.
import csv
import json
from pathlib import Path

import jax
# Use 64-bit floating point numbers in JAX (JAX uses 32-bit by default).
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import matplotlib
# 'Agg' draws figures straight to files, without opening a window.
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from nn_week42 import create_layers, INIT_ID
from physics_model import SIZES, SEED, POINTS_ID, train_points, validation_points, objective, components
from optimizers_jax import make_trainer

# Path(__file__).resolve().parent is the folder this file lies in; "/" joins
# paths with pathlib.
ROOT = Path(__file__).resolve().parent
CACHE = ROOT/'cache'/'optimizer_scan'
RESULTS = ROOT/'results'
FIGURES = ROOT/'figures'

GRID = 20
LAM = 5.0
VALIDATION_N = 41
RECORD_EVERY = 20
# optimizer: (learning rates, iterations), as recorded by the student
SCAN = {
    'adam':     ((0.001, 0.003, 0.01, 0.03), 800),
    'rmsprop':  ((0.001, 0.003, 0.01, 0.03), 800),
    'adagrad':  ((0.01, 0.03, 0.1, 0.3), 800),
    'momentum': ((0.0001, 0.0003, 0.001, 0.003, 0.01), 800),
}
NAMES = {'adam': 'Adam', 'rmsprop': 'RMSProp', 'adagrad': 'AdaGrad', 'momentum': 'Momentum'}
MODES = ('hard', 'soft')


def settings(mode, optimizer, rate, steps):
    """Everything that determines a run; a cached run is used only if equal."""
    return dict(mode=mode, optimizer=optimizer, learning_rate=rate, steps=steps,
                grid=GRID, lam=LAM if mode == 'soft' else None, sizes=list(SIZES),
                seed=SEED, initialization=INIT_ID, validation_n=VALIDATION_N,
                points=POINTS_ID)


def cache_path(mode, optimizer, rate):
    # One small JSON text file per run in the cache; {rate:g} writes 0.01 rather
    # than 0.010000.
    return CACHE/f'{mode}_{optimizer}_{rate:g}.json'


def record_trace(losses):
    """(iteration, loss) at iteration 1 and every RECORD_EVERY iterations."""
    # Index 0, every RECORD_EVERY-th iteration and the last one (np.r_ joins the
    # pieces; np.unique sorts and removes duplicates).
    idx = np.unique(np.r_[0, np.arange(RECORD_EVERY-1, len(losses), RECORD_EVERY), len(losses)-1])
    # Two columns: iteration number (counting from 1) and cost.
    return np.column_stack((idx+1, losses[idx]))


def count_spikes(trace, factor=3.0):
    """Rises of more than `factor` between recorded points."""
    values = trace[:, 1]
    values = values[np.isfinite(values)]
    # values[1:] > factor*values[:-1] compares every value with the one before it
    # (the two slices are shifted by one); np.sum counts the True values.
    return int(np.sum(values[1:] > factor*values[:-1]))


def run_mode_optimizer(mode, optimizer):
    """Train all learning rates of one optimizer; compile once and reuse."""
    # Learning rates to try and number of iterations for this optimizer.
    rates, steps = SCAN[optimizer]
    pending = []
    rows, traces = [], {}
    # First collect the runs that are already in the cache; the rest are trained
    # below ("pending").
    for rate in rates:
        path = cache_path(mode, optimizer, rate)
        if path.exists():
            # Read the JSON file back into a dictionary.
            saved = json.loads(path.read_text(encoding='utf-8'))
            if saved['settings'] == settings(mode, optimizer, rate, steps) and 'trace' in saved:
                print(f'CACHED {mode:4s} {optimizer:8s} {rate:g}', flush=True)
                rows.append(saved['row'])
                traces[rate] = np.asarray(saved['trace'], dtype=float)
                # continue skips the rest of the loop body and goes on to the next rate.
                continue
        pending.append(rate)

    if pending:
        # The same initial weights (seed 1) for every learning rate, so only the rate
        # differs between the runs.
        initial = create_layers(SIZES, np.random.default_rng(SEED))
        # Build the compiled training loop once (see optimizers_jax.py); it is reused
        # for every learning rate.
        trainer = make_trainer(objective(mode, train_points(GRID), LAM), optimizer, steps)
        # Compiled function giving the three cost terms on the validation points.
        validate = jax.jit(components(mode, validation_points(VALIDATION_N)))
        for rate in pending:
            weights, losses, alive = trainer(initial, jnp.asarray(rate))
            # JAX computes in the background; wait until the result is ready.
            jax.block_until_ready(weights)
            trace = record_trace(np.asarray(losses, dtype=float))
            diverged = not bool(alive)
            if diverged:
                validation = float('nan')
            else:
                # map(float, ...) turns each of the three returned values into a Python float.
                pde, ic, bc = map(float, validate(weights))
                validation = pde + LAM*(ic + bc)
            row = dict(method=mode, optimizer=optimizer, learning_rate=rate,
                       iterations=steps, diverged=diverged,
                       final_train_loss=float(trace[-1, 1]),
                       spikes_gt3x=count_spikes(trace),
                       validation_cost=validation)
            CACHE.mkdir(parents=True, exist_ok=True)
            # Store settings, result row and cost trace as one JSON text file
            # (.tolist() turns the NumPy array into a list that JSON can store).
            cache_path(mode, optimizer, rate).write_text(
                json.dumps(dict(settings=settings(mode, optimizer, rate, steps),
                                row=row, trace=trace.tolist())),
                encoding='utf-8')
            print(f'TRAIN  {mode:4s} {optimizer:8s} {rate:g}: '
                  f'validation={validation:.4g} spikes={row["spikes_gt3x"]}'
                  f'{" DIVERGED" if diverged else ""}', flush=True)
            rows.append(row)
            traces[rate] = trace
    # Sort the result rows by learning rate; key tells sort what to compare.
    rows.sort(key=lambda r: r['learning_rate'])
    return rows, traces


def plot(traces):
    """Training loss against iteration: rows hard/soft, one column per optimizer."""
    # Panels: one row per method, one column per optimizer; sharey='row' gives
    # each row a common y-axis.
    fig, axes = plt.subplots(2, len(SCAN), figsize=(13, 6.2), sharex=True,
                             sharey='row', constrained_layout=True)
    for i, mode in enumerate(MODES):
        for j, optimizer in enumerate(SCAN):
            ax = axes[i, j]
            # sorted(...items()) goes through the learning rates in increasing order.
            for rate, trace in sorted(traces[mode, optimizer].items()):
                # Log scale on the y-axis; values that are not positive cannot be drawn on a log
                # axis and are replaced by NaN (not drawn).
                ax.semilogy(trace[:, 0], np.where(trace[:, 1] > 0, trace[:, 1], np.nan),
                            label=f'$\\gamma={rate:g}$', linewidth=1.5)
            ax.set_title(f'{mode.capitalize()}, {NAMES[optimizer]}')
            ax.grid(alpha=.23)
            ax.legend(frameon=False, fontsize=8)
            if i == len(MODES) - 1:
                ax.set_xlabel('Iteration')
        axes[i, 0].set_ylabel('PDE MSE' if mode == 'hard' else 'PDE + 5(IC + BC) cost')  # revised by Claude (Anthropic), 2026-11-29
    fig.savefig(FIGURES/'c_optimizer_scan.pdf', bbox_inches='tight')
    plt.close(fig)
    print('Saved figures/c_optimizer_scan.pdf', flush=True)


def main():
    for folder in (RESULTS, FIGURES, CACHE):
        folder.mkdir(parents=True, exist_ok=True)
    rows, traces = [], {}
    for mode in MODES:
        for optimizer in SCAN:
            new_rows, new_traces = run_mode_optimizer(mode, optimizer)
            rows.extend(new_rows)
            traces[mode, optimizer] = new_traces
    columns = ['method', 'optimizer', 'learning_rate', 'iterations', 'diverged',
               'final_train_loss', 'spikes_gt3x', 'validation_cost']
    with (RESULTS/'c_optimizer_scan.csv').open('w', newline='', encoding='utf8') as f:
        # csv.DictWriter writes dictionaries as rows; fieldnames gives the column order.
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print('Saved results/c_optimizer_scan.csv', flush=True)
    plot(traces)
    return rows


# This block runs only when the file is started directly
# (python optimizer_scan.py), not when it is imported by another file.
if __name__ == '__main__':
    main()
