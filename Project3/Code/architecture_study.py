"""Project 3: architecture study at approximately fixed forward MAC budget.

LLM-assisted level 4, ChatGPT GPT-6, 2026-11-21.
Same PDE/trial functions, optimizers and evaluation grid as parts c/d.
Run with: python architecture_study.py
Results: results/e_architecture_rmse.csv
Revised by Claude (Anthropic), 2026-11-26: added the iteration study
(results/e_iterations_rmse.csv), see run_iterations().
Revised by Claude (Anthropic), 2026-11-29: every run is repeated for each seed in
SEEDS (cache file per seed, collocation layout POINTS_ID in the cache settings).
The CSV files keep one row per seed; mean and SE over the seeds are written to
the matching *_summary.csv files. A run that diverges is recorded with RMSE NaN
(diverged=True) instead of stopping the study; the summaries count such runs.
Revised by Claude (Anthropic), 2026-11-30, chosen by the student: the activation is
chosen per method from the seeded activation study (ACTIVATIONS): tanh for hard
(GELU was not better than tanh, and its deeper hard nets collapsed or diverged),
GELU for soft. The activation is part of the cache file name and settings.
Revised by Claude (Anthropic), 2026-11-30, chosen by the student: a collapse is
detected from the network itself: the standard deviation of the network output N
over the 41 x 41 validation grid (column network_output_std_validation41) below
COLLAPSE_STD. Hard budget extended with 5x30. The collocation and iteration studies
use one net per method (hard 2x22, soft 3x10).
"""
# Explanatory comments for beginners added by Claude (Anthropic), 2026-12-13.
# The code itself is unchanged.
import csv
import json
import time
from pathlib import Path

import jax
# Use 64-bit floating point numbers in JAX (JAX uses 32-bit by default).
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np

from nn_week42 import create_layers, network, INIT_ID
from physics_model import T_MAX, SEED, SEEDS, POINTS_ID, train_points, validation_points, objective, exact_solution
from seed_stats import summary_row, SUMMARY_HEADER
from physics_model import hard_u, soft_u
from optimizers_jax import make_trainer

# Path(__file__).resolve().parent is the folder this file lies in; "/" joins
# paths with pathlib.
ROOT = Path(__file__).resolve().parent
RESULT_FILE = ROOT / 'results' / 'e_architecture_rmse.csv'
BUDGET_FILE = ROOT / 'results' / 'e_budget_rmse.csv'
COLLOCATION_FILE = ROOT / 'results' / 'e_collocation_rmse.csv'
ITERATION_FILE = ROOT / 'results' / 'e_iterations_rmse.csv'
CACHE_DIR = ROOT / 'cache' / 'architectures'

# All other training choices are unchanged from the selected part-c/d runs.
ACTIVATIONS = {'hard': 'tanh', 'soft': 'gelu'}
# (hidden layers, nodes per layer) for the fixed-budget comparison.
ARCHITECTURES = ((1, 300), (2, 30), (3, 22), (5, 16), (10, 10))
# Varying the budget: depth varied at fixed width, chosen by the student, per method.
# Revised by Claude (Anthropic), 2026-11-25. Runs that are also in the fixed-budget
# study are reused from its cache (identical settings).
# Revised by Claude (Anthropic), 2026-11-30, chosen by the student: hard builds on
# the stable fixed-budget nets 2x30 and 3x22 (widths 30 and 22, more depths), since
# its deeper nets (5x16, 10x10) collapsed; soft keeps widths 30 and 10.
BUDGET_ARCHITECTURES = {
    'hard': ((2, 30), (3, 30), (4, 30), (5, 30),
             (2, 22), (3, 22), (4, 22), (5, 22)),
    'soft': ((2, 30), (3, 30), (5, 30),
             (2, 10), (3, 10), (5, 10), (10, 10)),
}
# Denser collocation grid, chosen by the student: dx = dt = 1/100, i.e. 101 x 51 =
# 5151 PDE points (boundaries included since 2026-11-29). Compared with the same
# nets on the standard 20 x 20 grid. Revised by Claude (Anthropic), 2026-11-25.
# Revised by Claude (Anthropic), 2026-11-30, chosen by the student: one cheap,
# stable net per method from the budget study (hard 2x22, soft 3x10).
COLLOCATION_RUNS = {'hard': ((2, 22, 101, 51),), 'soft': ((3, 10, 101, 51),)}
# Longer training, chosen by the student: one 40000-iteration run per method and
# seed on the standard 20 x 20 grid, evaluated at the checkpoints below. The weights
# after 5000 iterations correspond to the 5000-iteration runs above.
# Revised by Claude (Anthropic), 2026-11-26; nets per method since 2026-11-30.
ITERATION_RUNS = {'hard': ((2, 22),), 'soft': ((3, 10),)}
ITERATION_CHECKPOINTS = (5000, 10000, 20000, 40000)
# (method, optimizer, learning rate) for each method.
MODES = (('hard', 'momentum', 0.01), ('soft', 'adam', 0.001))
GRID = 20
STEPS = 5000
SOFT_LAMBDA = 5.0
# Evaluation grid for the RMSE against the analytical solution: 11 x-values
# times 101 t-values, the same points as the coarse Euler grid.
EVAL_NX = 11
EVAL_NT = 101
INIT = INIT_ID


# Multiplications in one forward pass for a net with 2 inputs, "layers" hidden
# layers of "width" nodes and 1 output; used for the relative cost column.
def macs(layers, width):
    """Fully connected 2-input/1-output forward-pass multiply-accumulate count."""
    return (layers - 1) * width**2 + 3 * width


# Number of weights and biases in the net.
def param_count(layers, width):
    return (layers - 1) * width**2 + (layers + 3) * width + 1


def initial_layers(sizes, seed, activation):
    """Use the SAME centralized initialization as the activation study."""
    return create_layers(sizes, np.random.default_rng(seed), activation)


# Evaluation points (x, t), one row per point, and the analytical solution at
# the same points (reference).
def evaluation_points():
    xx, tt = np.meshgrid(np.linspace(0, 1, EVAL_NX),
                         np.linspace(0, T_MAX, EVAL_NT), indexing='xy')
    return jnp.asarray(np.column_stack((xx.ravel(), tt.ravel()))), exact_solution(xx, tt)


def eval_rmse(params, mode, points, reference):
    fun = hard_u if mode == 'hard' else soft_u
    # Network prediction at the evaluation points, reshaped to the same 2D shape
    # as the reference so the two can be subtracted element by element.
    pred = np.asarray(fun(params, points, ACTIVATIONS[mode])).reshape(reference.shape)
    if not np.isfinite(pred).all():
        raise RuntimeError('Nonfinite prediction encountered.')
    # Root mean squared error over all evaluation points.
    return float(np.sqrt(np.mean((pred - reference)**2)))


# A run has collapsed when its network output N is (almost) constant over the
# domain: the standard deviation of N over the 41 x 41 validation grid is below
# COLLAPSE_STD. Collapsed runs found so far have a spread of 1e-6 or less, while
# a trained net varies by order one. Revised by Claude (Anthropic), 2026-11-30.
COLLAPSE_STD = 1e-3
# [0] picks the PDE points (the first of the four point sets).
VALIDATION_GRID = validation_points(41)[0]


def output_spread(params, mode):
    """Standard deviation of the network output N over the validation grid."""
    # Collapse check: network output N over the validation grid; its standard
    # deviation is close to zero if N is (almost) constant.
    n = np.asarray(network(params, VALIDATION_GRID, ACTIVATIONS[mode]))
    # "a if condition else b": the spread, or NaN if the output is not finite.
    return float(np.std(n)) if np.isfinite(n).all() else float('nan')


# Save the trained weights, RMSE and training time in one compressed .npz file.
# json.dumps turns the settings dictionary into a text string. tree_leaves lists
# the weight arrays in order, and **{...} stores them as param_0, param_1, ...
def save_cache(path, settings, params, rmse, seconds):
    path.parent.mkdir(parents=True, exist_ok=True)
    leaves = jax.tree_util.tree_leaves(params)
    np.savez_compressed(path, settings=json.dumps(settings), rmse=rmse,
                        train_wall_seconds=seconds,
                        **{f'param_{i}': np.asarray(p) for i,p in enumerate(leaves)})


# Load a saved run, but only if it was trained with exactly the same settings.
# Otherwise return None, so that the run is trained again.
def load_cache(path, settings, sizes):
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as saved:
        if json.loads(str(saved['settings'])) != settings:
            return None
        params = [(jnp.asarray(saved[f'param_{2*i}']),
                   jnp.asarray(saved[f'param_{2*i+1}']))
                  for i in range(len(sizes)-1)]
        return params, float(saved['rmse']), float(saved['train_wall_seconds'])


# Train (or load from the cache) one net for one method and seed, and return
# one result row for the CSV file.
def run_one(layers, width, mode, optimizer, rate, points, reference, pde_points,
            grid=GRID, seed=SEED):
    activation = ACTIVATIONS[mode]
    # Layer sizes, e.g. layers=2, width=30 gives (2, 30, 30, 1).
    # (width,) * layers repeats the one-element tuple "layers" times.
    sizes = (2,) + (width,) * layers + (1,)
    # All settings that define the run. They are stored with the cache file and
    # must match exactly for the cached result to be reused.
    settings = dict(activation=activation, sizes=list(sizes), mode=mode,
                    optimizer=optimizer, rate=rate, grid=grid, steps=STEPS,
                    lam=SOFT_LAMBDA if mode=='soft' else None,
                    init=INIT, seed=seed, eval_nx=EVAL_NX, eval_nt=EVAL_NT,
                    points=POINTS_ID)
    suffix = '' if grid == GRID else f'_{grid}pts'
    path = CACHE_DIR / f'{mode}_{layers}x{width}_{activation}{suffix}_seed{seed}.npz'
    cached = load_cache(path, settings, sizes)
    if cached is not None:
        params, rmse, seconds = cached
        # Format codes: {mode:4s} pads the text to 4 characters, {width:<3d} writes an
        # integer left-aligned in 3 characters, {rmse:.7g} gives 7 significant digits.
        print(f'CACHED {mode:4s} {layers}x{width:<3d} seed {seed} RMSE={rmse:.7g}', flush=True)
    else:
        # Not in the cache: train. objective() builds the cost function (see
        # physics_model.py), make_trainer() the compiled training loop
        # (see optimizers_jax.py).
        start_params = initial_layers(sizes, seed, activation)
        loss = objective(mode, pde_points, SOFT_LAMBDA, activation)
        trainer = make_trainer(loss, optimizer, STEPS)
        # time.perf_counter() is a clock; the difference gives the training time,
        # including JAX's compilation the first time.
        start = time.perf_counter()
        params, losses, alive = trainer(start_params, jnp.asarray(rate, dtype=jnp.float64))
        # JAX computes in the background; wait until the result is ready before
        # stopping the clock.
        jax.block_until_ready(params)
        seconds = time.perf_counter() - start
        # Diverged if the trainer stopped the run (alive is False) or any cost is
        # not a finite number.
        if not bool(alive) or not np.isfinite(np.asarray(losses)).all():
            rmse = float('nan')  # diverged; counted in the summaries
            print(f'DIVERGED {mode} {layers}x{width} seed {seed}', flush=True)
        else:
            rmse = eval_rmse(params, mode, points, reference)
        save_cache(path, settings, params, rmse, seconds)
        print(f'TRAIN  {mode:4s} {layers}x{width:<3d} seed {seed} RMSE={rmse:.7g} '
              f'time={seconds:.1f}s (compilation included)', flush=True)

    # The result row. The order of the values matches the column names in
    # write_results(); the last three are RMSE, time and output spread.
    return [f'{layers}x{width}', mode, optimizer, rate,
            layers, width, param_count(layers,width), macs(layers,width),
            round(macs(layers,width)/macs(2,30), 6), activation, INIT,
            grid, STEPS, seed, SOFT_LAMBDA if mode=='soft' else '',
            EVAL_NX, EVAL_NT, rmse, seconds, output_spread(params, mode)]


def run_iterations(layers, width, mode, optimizer, rate, points, reference, pde_points,
                   seed=SEED):
    """One long run; training loss and RMSE at each checkpoint.

    Revised by Claude (Anthropic), 2026-11-26. Same settings as run_one, except
    the number of iterations. The weights after every step are returned by the
    trainer (return_path=True), and the checkpoints are taken from that path, so
    the optimizer state is never reset.
    """
    activation = ACTIVATIONS[mode]
    sizes = (2,) + (width,) * layers + (1,)
    # The run is trained once for the largest checkpoint (40000 iterations), and
    # the weights after 5000, 10000 and 20000 steps are taken from the same run.
    steps = max(ITERATION_CHECKPOINTS)
    settings = dict(activation=activation, sizes=list(sizes), mode=mode,
                    optimizer=optimizer, rate=rate, grid=GRID, steps=steps,
                    checkpoints=list(ITERATION_CHECKPOINTS),
                    lam=SOFT_LAMBDA if mode=='soft' else None,
                    init=INIT, seed=seed, eval_nx=EVAL_NX, eval_nt=EVAL_NT,
                    points=POINTS_ID)
    path = CACHE_DIR / f'{mode}_{layers}x{width}_{activation}_iterations_seed{seed}.npz'
    results = None
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            # Reuse the saved results only if the settings match and the file also holds
            # the output spreads ('n_std'). .tolist() turns NumPy arrays into Python lists.
            if json.loads(str(saved['settings'])) == settings and 'n_std' in saved.files:
                results = (saved['losses'].tolist(), saved['rmse'].tolist(),
                           float(saved['train_wall_seconds']), saved['n_std'].tolist())
                print(f'CACHED {mode:4s} {layers}x{width:<3d} {steps} iterations seed {seed}', flush=True)
    if results is None:
        loss = objective(mode, pde_points, SOFT_LAMBDA, activation)
        # return_path=True: the trainer also returns the weights after every step.
        trainer = make_trainer(loss, optimizer, steps, return_path=True)
        start = time.perf_counter()
        params, losses, alive, weight_path = trainer(initial_layers(sizes, seed, activation),
                                                     jnp.asarray(rate, dtype=jnp.float64))
        jax.block_until_ready(params)
        seconds = time.perf_counter() - start
        diverged = not bool(alive) or not np.isfinite(np.asarray(losses)).all()
        if diverged:
            print(f'DIVERGED {mode} {layers}x{width} {steps} iterations seed {seed}', flush=True)
        # Weights after k updates; the cost is evaluated for exactly these weights
        # (the trainer's loss history lags one update behind the weight path).
        # weight_path holds the weights after every step; w[k-1] picks the weights after
        # k steps from every array (tree_map applies the lambda to each W and b).
        checkpoints = [jax.tree_util.tree_map(lambda w: w[k-1], weight_path)
                       for k in ITERATION_CHECKPOINTS]
        # finite(w) is True if every weight array is free of NaN and infinity.
        # all(... for p in ...) is True only if the check holds for every array.
        finite = lambda w: all(np.isfinite(np.asarray(p)).all() for p in jax.tree_util.tree_leaves(w))
        # List comprehensions: one value per checkpoint, NaN for weights that are not
        # finite.
        checkpoint_losses = [float(loss(w)) if finite(w) else float('nan') for w in checkpoints]
        checkpoint_rmse = [eval_rmse(w, mode, points, reference) if finite(w) else float('nan')
                           for w in checkpoints]
        checkpoint_std = [output_spread(w, mode) for w in checkpoints]
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, settings=json.dumps(settings),
                            losses=np.asarray(checkpoint_losses),
                            rmse=np.asarray(checkpoint_rmse), train_wall_seconds=seconds,
                            n_std=np.asarray(checkpoint_std))
        results = (checkpoint_losses, checkpoint_rmse, seconds, checkpoint_std)
        print(f'TRAIN  {mode:4s} {layers}x{width:<3d} {steps} iterations seed {seed} '
              f'time={seconds:.1f}s (compilation included)', flush=True)
    losses, rmses, seconds, spreads = results
    # zip runs through the checkpoints and their cost and RMSE side by side.
    for k, cost, rmse in zip(ITERATION_CHECKPOINTS, losses, rmses):
        print(f'       {k:6d} iterations: training cost={cost:.4g} RMSE={rmse:.4g}', flush=True)
    # One result row per checkpoint.
    return [[f'{layers}x{width}', mode, optimizer, rate, layers, width,
             param_count(layers, width), activation, INIT, GRID, k, seed,
             SOFT_LAMBDA if mode=='soft' else '', EVAL_NX, EVAL_NT, cost, rmse,
             steps, seconds, spread]
            for k, cost, rmse, spread in zip(ITERATION_CHECKPOINTS, losses, rmses, spreads)]


def write_iteration_results(rows, path=ITERATION_FILE):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        # csv.writer writes Python lists as comma-separated lines; writerow writes one
        # row (here the column names), writerows writes all the result rows.
        writer = csv.writer(f)
        writer.writerow(['architecture', 'method', 'optimizer', 'learning_rate',
                         'hidden_layers', 'nodes_per_hidden_layer', 'parameters',
                         'activation', 'initialization', 'training_grid', 'iterations',
                         'seed', 'lambda_train', 'test_nx', 'test_nt', 'training_cost',
                         'rmse_domain_11x101', 'total_iterations_of_run',
                         'training_wall_seconds_whole_run_incl_compile',
                         'network_output_std_validation41'])
        writer.writerows(rows)


def write_summary(rows, path, keys, values, spread_index=19):
    """Mean and SE over the seeds, one row per group.

    rows: per-seed rows as written by write_results/write_iteration_results;
    keys: column indices that define a group; values: (name, column index) pairs.
    n_collapsed counts the runs whose network output spread (column spread_index)
    is below COLLAPSE_STD.
    Revised by Claude (Anthropic), 2026-11-29; collapse from the spread 2026-11-30.
    """
    # Collect the per-seed rows into groups (for example all seeds of hard 2x30 on
    # the 20x20 grid). groups maps the group key, a tuple of column values, to the
    # list of rows. setdefault creates an empty list the first time a key is seen.
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        # *SUMMARY_HEADER unpacks the list into the surrounding list.
        writer.writerow(['group', 'quantity', *SUMMARY_HEADER, 'n_collapsed'])
        for key, members in groups.items():
            for name, index in values:
                # The values of one quantity (e.g. RMSE) for all seeds in the group.
                vals = [m[index] for m in members]
                # Count the collapsed runs: output spread finite and below COLLAPSE_STD.
                collapsed = sum(1 for m in members
                                if np.isfinite(m[spread_index]) and m[spread_index] < COLLAPSE_STD)
                # ' '.join(...) writes the group key as one text, e.g. "2x30 hard 20".
                writer.writerow([' '.join(str(k) for k in key), name,
                                 *summary_row(vals), collapsed])


def summary_path(path):
    # e_architecture_rmse.csv -> e_architecture_rmse_summary.csv
    # (path.stem is the file name without the extension).
    return path.with_name(path.stem + '_summary.csv')


def write_results(rows, path=RESULT_FILE):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['architecture', 'method', 'optimizer', 'learning_rate',
                         'hidden_layers', 'nodes_per_hidden_layer', 'parameters',
                         'forward_macs', 'mac_ratio_to_2x30', 'activation',
                         'initialization', 'training_grid', 'iterations', 'seed',
                         'lambda_train', 'test_nx', 'test_nt',
                         'rmse_domain_11x101', 'training_wall_seconds_incl_compile',
                         'network_output_std_validation41'])
        writer.writerows(rows)


def main():
    points, reference = evaluation_points()
    pde_points = train_points(GRID)
    # Per-seed rows: group by architecture (0), method (1) and training grid (11);
    # summarise RMSE (17) and training time (18).
    # Column numbers in the result rows: which columns define a group, and which
    # quantities are summarised.
    arch_keys, arch_values = (0, 1, 11), (('rmse_domain_11x101', 17),
                                          ('training_wall_seconds_incl_compile', 18))
    rows = []
    # Fixed-budget study: every architecture, method and seed.
    for layers, width in ARCHITECTURES:
        for mode, optimizer, rate in MODES:
            for seed in SEEDS:
                rows.append(run_one(layers, width, mode, optimizer, rate,
                                    points, reference, pde_points, seed=seed))
                # The file is rewritten after every run, so that finished results are kept if a
                # later run fails.
                write_results(rows) # retain completed results if a later training fails
    write_summary(rows, summary_path(RESULT_FILE), arch_keys, arch_values)
    print(f'COMPLETED {len(rows)} runs: {RESULT_FILE}', flush=True)

    # Varying budget: different depths at fixed width, per method.
    budget_rows = []
    for mode, optimizer, rate in MODES:
        for layers, width in BUDGET_ARCHITECTURES[mode]:
            for seed in SEEDS:
                budget_rows.append(run_one(layers, width, mode, optimizer, rate,
                                           points, reference, pde_points, seed=seed))
                write_results(budget_rows, BUDGET_FILE)
    write_summary(budget_rows, summary_path(BUDGET_FILE), arch_keys, arch_values)
    print(f'COMPLETED {len(budget_rows)} runs: {BUDGET_FILE}', flush=True)

    # Denser collocation grid: each net on the standard 20x20 grid and on 101x51.
    collocation_rows = []
    for mode, optimizer, rate in MODES:
        for layers, width, nx, nt in COLLOCATION_RUNS[mode]:
            for seed in SEEDS:
                # Reference: the same net on the standard grid (from the cache).
                collocation_rows.append(run_one(layers, width, mode, optimizer, rate,
                                                points, reference, pde_points, seed=seed))
                collocation_rows.append(run_one(layers, width, mode, optimizer, rate,
                                                points, reference, train_points(nx, nt),
                                                grid=f'{nx}x{nt}', seed=seed))
                write_results(collocation_rows, COLLOCATION_FILE)
    write_summary(collocation_rows, summary_path(COLLOCATION_FILE), arch_keys, arch_values)
    print(f'COMPLETED {len(collocation_rows)} runs: {COLLOCATION_FILE}', flush=True)

    # Longer training: training cost and RMSE at 5000, 10000, 20000 and 40000 steps.
    # "+=" adds the rows of one run (one per checkpoint) to the list.
    iteration_rows = []
    for mode, optimizer, rate in MODES:
        for layers, width in ITERATION_RUNS[mode]:
            for seed in SEEDS:
                iteration_rows += run_iterations(layers, width, mode, optimizer, rate,
                                                 points, reference, pde_points, seed=seed)
                write_iteration_results(iteration_rows)
    # Group by architecture (0), method (1) and iterations (10); cost (15), RMSE (16).
    write_summary(iteration_rows, summary_path(ITERATION_FILE), (0, 1, 10),
                  (('training_cost', 15), ('rmse_domain_11x101', 16)))
    print(f'COMPLETED {len(iteration_rows)} checkpoints: {ITERATION_FILE}', flush=True)
    return rows, budget_rows, collocation_rows, iteration_rows


# This block runs only when the file is started directly
# (python architecture_study.py), not when it is imported by another file.
if __name__ == '__main__':
    main()
