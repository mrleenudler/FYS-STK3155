"""FYS-STK3155 Project 3, part c: selected experiments and comparisons.

LLM-assisted level 4, ChatGPT GPT-6, 2026-11-15.
Cached training runs are reused. Figures limited to the agreed experiments.
Whole-domain RMSE is saved in results/c_domain_rmse.csv.
Revised by Claude (Anthropic), 2026-11-29: every comparison uses the runs of all
seeds in SEEDS. Per-seed values are written to the CSV files, mean and SE over the
seeds to the *_summary.csv files, and the figures draw seed 1 thick and seeds 2-5
thin. Activation caches are stored per seed with the collocation layout.
"""
# Explanatory comments for beginners added by Claude (Anthropic), 2026-12-13.
# The code itself is unchanged.
#
# "from X import main as scan" imports the function main from X under the
# name scan.
from scan_adam import main as scan
from long_runs import main as long

import csv
import json
from pathlib import Path
import jax
# Use 64-bit floating point numbers in JAX (JAX uses 32-bit by default).
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import matplotlib
# 'Agg' draws figures straight to files, without opening a window.
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
# part_b is imported as a module: part_b.T1, part_b.run_simulation, ... are
# the time points and functions of the Forward Euler part.
import part_b
from physics_model import hard_u,soft_u,exact_solution
from physics_model import SIZES, SEED, SEEDS, POINTS_ID, train_points, objective
from seed_stats import summary_row, SUMMARY_HEADER, seed_style, SEED_NOTE
from long_runs import load as load_long
from nn_week42 import create_layers, INIT_ID
from optimizers_jax import make_trainer

# Path(__file__).resolve().parent is the folder this file lies in; "/" joins
# paths with pathlib.
ROOT=Path(__file__).resolve().parent
FIGURES=ROOT/'figures'
RESULTS=ROOT/'results'

# Part d: change only the hidden-layer activation. The comparison uses
# the already-selected optimizers, learning rates, and soft lambda.
# LLM-assisted level 4, ChatGPT GPT-6, 2026-11-18.
ACTIVATIONS=('tanh','sigmoid','relu','gelu','softplus')
ACTIVATION_GRID=20
ACTIVATION_STEPS=5000
ACTIVATION_LAMBDA=5.0
ACTIVATION_CONFIGS=(('hard','momentum',.01),('soft','adam',.001))
RUN_PREVIOUS_FIGURES=False
RUN_ACTIVATION_STUDY=True
RUN_MAX_ERROR_PLOT=True


# Network prediction u(x, t) for arrays x and t of any (matching) shape.
def predictions(params,mode,x,t,activation='tanh'):
    # np.broadcast_arrays expands x and t to a common shape (e.g. a single t
    # repeated for every x).
    x,t=np.broadcast_arrays(np.asarray(x,dtype=float),np.asarray(t,dtype=float))
    # One row (x, t) per point.
    points=jnp.asarray(np.column_stack((x.ravel(),t.ravel())))
    fun=hard_u if mode=='hard' else soft_u
    # jax.jit compiles the prediction; the result is turned back into a NumPy array
    # with the same shape as x.
    return np.asarray(jax.jit(lambda p, pts: fun(p, pts, activation))(params,points)).reshape(x.shape)


def measures(pred,reference):
    delta=pred-reference
    # Three error measures: RMSE, mean absolute error and maximum absolute error.
    return np.sqrt(np.mean(delta**2)),np.mean(np.abs(delta)),np.max(np.abs(delta))



MAIN_MODELS=(('Hard (Momentum)','hard','momentum',.01),
             ('Soft (Adam, lambda=5)','soft','adam',.001))
ACTIVATION_COLORS={'tanh':'#1f77b4','sigmoid':'#ff7f0e','relu':'#2ca02c',
                   'gelu':'#d62728','softplus':'#9467bd'}
PRETTY={'relu':'ReLU','gelu':'GELU'}


# Load the trained main model (from long_runs.py) for one method and seed;
# run[0] is the list of weights.
def main_model(mode,optimizer,gamma,seed):
    run=load_long(mode,optimizer,gamma,seed=seed)
    if run is None:
        raise FileNotFoundError(f'Long-run cache missing ({mode}, seed {seed}). Run long_runs.py first.')
    return run[0]


def write_summary(path, header, groups):
    """groups: list of (key columns, values over seeds)."""
    with path.open('w', newline='', encoding='utf8') as f:
        writer = csv.writer(f)
        # [*header, *SUMMARY_HEADER] joins the two lists into one ("*" unpacks a list).
        writer.writerow([*header, *SUMMARY_HEADER])
        for keys, values in groups:
            writer.writerow([*keys, *summary_row(values)])


def whole_domain_rmse():
    """Compute common-grid RMSE at 11 x positions and 101 time positions.

    The dx=1/100 Euler solution is sampled at the 11 shared x positions;
    all four methods use the identical 11x101 evaluation points.
    No interpolation. No network retraining. No additional figure.
    LLM-assisted level 4, ChatGPT GPT-6, 2026-11-15.
    Revised by Claude (Anthropic), 2026-11-29: one RMSE per seed for the networks
    (results/c_domain_rmse.csv), mean and SE in results/c_domain_rmse_summary.csv.
    The Euler solutions are deterministic (one value).
    """
    RESULTS.mkdir(exist_ok=True)
    nx, nt = 11, 101
    xs = np.linspace(0, 1, nx)
    ts = np.linspace(0, part_b.T_STOP, nt)
    # indexing='xy' gives arrays of shape (number of t, number of x).
    xx, tt = np.meshgrid(xs, ts, indexing='xy')
    exact = exact_solution(xx, tt)

    entries = []
    groups = []
    for label, mode, optimizer, gamma in MAIN_MODELS:
        values = []
        for seed in SEEDS:
            pred = predictions(main_model(mode, optimizer, gamma, seed), mode, xx, tt)
            rmse = float(np.sqrt(np.mean((pred - exact) ** 2)))
            entries.append([label, nx, nt, seed, rmse])
            values.append(rmse)
        groups.append(([label, nx, nt], values))

    for intervals in (10, 100):
        ratio = part_b.MAIN_RATIO
        dt = ratio / intervals**2
        # Time between the evaluation times; the Euler run must hit every one of them
        # exactly (checked below), so no interpolation is needed.
        snapshot_interval = float(ts[1] - ts[0])
        steps_between = round(snapshot_interval / dt)
        if not np.isclose(steps_between * dt, snapshot_interval, rtol=0, atol=1e-12):
            raise ValueError('Euler time steps do not match the evaluation grid.')
        x_euler = np.linspace(0, 1, intervals + 1)
        u_initial = np.sin(np.pi * x_euler)
        u_initial[0] = 0.0
        u_initial[-1] = 0.0
        snapshots = part_b.forward_euler_snapshots(
            u_initial, ratio, steps_between, nt
        )
        # Both Euler grids include x=0,0.1,...,1 exactly.
        # Keep every (intervals/10)-th column: the 11 x-values 0, 0.1, ..., 1.
        # "::k" in a slice means every k-th element.
        snapshots = snapshots[:, ::intervals // (nx-1)]
        assert snapshots.shape == exact.shape
        rmse = float(np.sqrt(np.mean((snapshots - exact) ** 2)))
        label = f'Forward Euler dx=1/{intervals}'
        entries.append([label, nx, nt, '', rmse])
        groups.append(([label, nx, nt], [rmse]))

    path = RESULTS / 'c_domain_rmse.csv'
    with path.open('w', newline='', encoding='utf8') as f:
        writer = csv.writer(f)
        writer.writerow(['method', 'n_x', 'n_t', 'seed', 'rmse'])
        writer.writerows(entries)
    write_summary(RESULTS / 'c_domain_rmse_summary.csv', ['method', 'n_x', 'n_t'], groups)
    # summary_row gives [n, mean, SE, min, max, n_diverged] (see seed_stats.py).
    for keys, values in groups:
        row = summary_row(values)
        print(f'{keys[0]:24s} RMSE = {row[1]:.4g} +- {row[2]:.2g} (SE, {row[0]} values)', flush=True)
    # relative_to(ROOT) prints the path relative to the Code folder.
    print(f'Saved {path.relative_to(ROOT)} and c_domain_rmse_summary.csv')
    return entries


def compare():
    """Absolute error at t1 and t2 for the main models and both Euler grids.

    Revised by Claude (Anthropic), 2026-11-29: all seeds (seed 1 thick, the others
    thin); per-seed values in c_analytic_t1_t2_lambda5.csv, mean and SE in
    c_analytic_t1_t2_summary.csv.
    """
    FIGURES.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    # Check that t1 and t2 are the agreed times 0.055 and 0.305.
    assert np.isclose(part_b.T1,.055) and np.isclose(part_b.T2,.305)
    euler10=part_b.run_simulation(10,part_b.MAIN_RATIO)
    euler100=part_b.run_simulation(100,part_b.MAIN_RATIO)
    rows=[]
    groups={}
    x101=np.linspace(0,1,101)
    x_plot=np.linspace(0,1,401)
    fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    # zip pairs each panel with its time point: (panel 1, t1), (panel 2, t2).
    for ax,(tag,t,key) in zip(axes,[('t1',part_b.T1,'u1'),('t2',part_b.T2,'u2')]):
        reference=exact_solution(x101,t)
        for (label,mode,optimizer,gamma),color in zip(MAIN_MODELS,('#2672ac','#d17530')):
            plot_label=r'Soft (Adam, $\lambda=5$)' if mode=='soft' else label
            for seed in SEEDS:
                params=main_model(mode,optimizer,gamma,seed)
                # np.full_like(x101, t) makes an array like x101 filled with t: the points
                # (x, t) for all x at this time.
                y101=predictions(params,mode,x101,np.full_like(x101,t))
                rmse,mae,maximum=measures(y101,reference)
                rows.append([tag,t,label,seed,len(x101),rmse,mae,maximum])
                # groups collects the RMSE of all seeds per (time, method); setdefault creates
                # an empty list the first time a key is seen.
                groups.setdefault((tag,t,label,len(x101)),[]).append(rmse)
                y_plot=predictions(params,mode,x_plot,np.full_like(x_plot,t))
                ax.plot(x_plot,np.abs(y_plot-exact_solution(x_plot,t)),
                        # Legend label only for seed 1, so each method appears once in the legend.
                        # **seed_style(seed) passes line width and transparency (seed 1 thick).
                        label=plot_label if seed==SEED else None,color=color,**seed_style(seed))
        for name,run,color in [('10',euler10,'#8050a7'),('100',euler100,'#368b62')]:
            y=run[key]
            ref=exact_solution(run['x'],t)
            rmse,mae,maximum=measures(y,ref)
            label=f'Forward Euler dx=1/{name}'
            rows.append([tag,t,label,'',len(y),rmse,mae,maximum])
            groups[(tag,t,label,len(y))]=[rmse]
            ax.plot(run['x'],np.abs(y-ref),
                    label=rf'Euler, $\Delta x=1/{name}$',color=color,
                    marker='o' if name=='10' else None,markersize=3.3,
                    linestyle='None' if name=='10' else '--',linewidth=1.35)
        ax.set(title=f'{tag}: t={t:.3f}',xlabel='Position $x$',
               ylabel='Absolute error',xlim=(0,1),ylim=(0,None))
        ax.grid(alpha=.2)
    # Collect the legend entries from the right panel and draw one shared legend
    # below both panels.
    handles,labels=axes[1].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=2,frameon=False,
               title=f'PINNs: {SEED_NOTE}',title_fontsize=8)
    fig.savefig(FIGURES/'c_analytic_absolute_errors_t1_t2.pdf',bbox_inches='tight')
    plt.close(fig)
    with (RESULTS/'c_analytic_t1_t2_lambda5.csv').open('w',newline='',encoding='utf8') as f:
        # Two statements on one line, separated by ";".
        w=csv.writer(f);w.writerow(['time_label','time','method','seed','n_x','rmse','mae','max_abs'])
        w.writerows(rows)
    write_summary(RESULTS/'c_analytic_t1_t2_summary.csv',['time_label','time','method','n_x'],
                  # groups.items() gives (key, values) pairs; list(k) turns the key tuple into a list.
                  [(list(k),v) for k,v in groups.items()])
    print('Saved c_analytic_absolute_errors_t1_t2.pdf, c_analytic_t1_t2_lambda5.csv and c_analytic_t1_t2_summary.csv')
    whole_domain_rmse()
    return rows


def activation_cache(mode, activation, seed=SEED):
    """One saved weight set per activation, method and seed."""
    return ROOT/'cache'/'activations'/f'{mode}_{activation}_seed{seed}.npz'


# Weights for one activation, method and seed: the tanh models are the main
# models from long_runs.py; the other activations are loaded from the cache or
# trained here.
def activation_weights(mode, activation, optimizer, gamma, seed=SEED):
    """Reuse tanh weights; train other activations only if cache is absent."""
    if activation=='tanh':
        existing=load_long(mode,optimizer,gamma,seed=seed)
        if existing is None:
            raise FileNotFoundError('Original tanh training cache is missing.')
        print(f'CACHED {mode:4s} tanh seed {seed} (part-c reference)',flush=True)
        return existing[0]

    path=activation_cache(mode,activation,seed)
    # The settings that define the run; a cached file is reused only if its stored
    # settings are exactly the same.
    expected=dict(mode=mode, activation=activation, sizes=list(SIZES),
                  optimizer=optimizer, gamma=gamma, lambda_train=(ACTIVATION_LAMBDA if mode=='soft' else None),
                  steps=ACTIVATION_STEPS, grid=ACTIVATION_GRID, seed=seed,
                  initialization=INIT_ID, points=POINTS_ID,
                  gelu_approximate=False)
    if path.exists():
        # .npz file: a zip of NumPy arrays, read like a dictionary; json.loads turns the
        # stored settings text back into a dictionary.
        with np.load(path,allow_pickle=False) as saved:
            if json.loads(str(saved['settings'])) == expected:
                weights=[(jnp.asarray(saved[f'param_{2*i}']),jnp.asarray(saved[f'param_{2*i+1}']))
                         for i in range(len(SIZES)-1)]
                print(f'CACHED {mode:4s} {activation} seed {seed}',flush=True)
                return weights
    print(f'TRAIN  {mode:4s} {activation} seed {seed}: {ACTIVATION_STEPS} iterations',flush=True)
    # Not in the cache: train with the seeded initial weights for this activation.
    initial=create_layers(SIZES,np.random.default_rng(seed),activation)
    loss=objective(mode,train_points(ACTIVATION_GRID),ACTIVATION_LAMBDA,activation)
    # make_trainer(...) builds the compiled training loop (see optimizers_jax.py)
    # and calls it right away with the initial weights and the learning rate.
    weights,losses,alive=make_trainer(loss,optimizer,ACTIVATION_STEPS)(initial,jnp.asarray(gamma))
    # JAX computes in the background; wait until the result is ready.
    jax.block_until_ready(weights)
    if not bool(alive) or not np.all(np.isfinite(np.asarray(losses))):
        # Kept with NaN results and counted as diverged in the summary.
        print(f'DIVERGED {mode} {activation} seed {seed}',flush=True)
    path.parent.mkdir(parents=True,exist_ok=True)
    # Save the settings and the weight arrays (param_0, param_1, ...).
    np.savez_compressed(path,settings=json.dumps(expected),
                        **{f'param_{i}':np.asarray(p) for i,p in enumerate(
                            jax.tree_util.tree_leaves(weights))})
    return weights


def activation_study():
    """Produce the requested error plot and per-activation RMSE data.

    t1/t2 RMSE: 101 x-positions. Whole-domain RMSE: common 11x101 grid.
    Analytical solution is for comparison after training, not in the loss.
    LLM-assisted level 4, ChatGPT GPT-6, 2026-11-18.
    Revised by Claude (Anthropic), 2026-11-29: all seeds; per-seed rows in
    d_activation_rmse.csv, mean and SE in d_activation_rmse_summary.csv.
    """
    FIGURES.mkdir(parents=True,exist_ok=True)
    RESULTS.mkdir(parents=True,exist_ok=True)
    times=(part_b.T1,part_b.T2)
    x_plot=np.linspace(0,1,101)
    x_domain=np.linspace(0,1,11)
    t_domain=np.linspace(0,part_b.T_STOP,101)
    xx,tt=np.meshgrid(x_domain,t_domain,indexing='xy')
    domain_ref=exact_solution(xx,tt)

    # 2 x 2 panels: rows = method (hard, soft), columns = time (t1, t2).
    fig,axes=plt.subplots(2,2,figsize=(11.5,7.3),constrained_layout=True)
    rows=[]
    groups=[]
    # enumerate gives the row number together with each configuration.
    for row,(mode,optimizer,gamma) in enumerate(ACTIVATION_CONFIGS):
        for activation in ACTIVATIONS:
            per_seed=[]
            for seed in SEEDS:
                params=activation_weights(mode,activation,optimizer,gamma,seed)
                domain_prediction=predictions(params,mode,xx,tt,activation)
                domain_rmse=float(np.sqrt(np.mean((domain_prediction-domain_ref)**2)))
                values=[]
                for col,t in enumerate(times):
                    pred=predictions(params,mode,x_plot,np.full_like(x_plot,t),activation)
                    err=np.abs(pred-exact_solution(x_plot,t))
                    values.append(float(np.sqrt(np.mean(err**2))))
                    axes[row,col].plot(x_plot,err,color=ACTIVATION_COLORS[activation],
                                       # PRETTY.get(activation, activation) gives the nicer name if there is one
                                       # (ReLU, GELU), otherwise the name itself.
                                       label=PRETTY.get(activation,activation) if seed==SEED else None,
                                       **seed_style(seed,faint=True))
                rows.append([mode,optimizer,gamma,ACTIVATION_LAMBDA if mode=='soft' else '',
                             # *values puts the two t1/t2 RMSE values into the row.
                             activation,ACTIVATION_GRID,ACTIVATION_STEPS,seed,*values,domain_rmse])
                per_seed.append([*values,domain_rmse])
            # per_seed becomes a 2D array: one row per seed, columns t1, t2, domain.
            # per_seed[:, j] below is column j (that quantity for all seeds).
            per_seed=np.asarray(per_seed)
            for j,name in enumerate(('rmse_t1_101x','rmse_t2_101x','rmse_domain_11x101')):
                groups.append(([mode,optimizer,gamma,activation,name],per_seed[:,j]))
            s=summary_row(per_seed[:,2])
            print(f'{mode:4s} {activation:8s}: domain RMSE = {s[1]:.4g} +- {s[2]:.2g} (SE)',flush=True)
        for col,t in enumerate(times):
            ax=axes[row,col]
            ax.set(title=f'{mode.capitalize()} constraints, t={t:.3f}',xlabel='Position $x$',
                   ylabel='Absolute error (symlog)',xlim=(0,1))
            # ReLU's error is orders of magnitude higher. A symmetric-log
            # axis keeps zero visible and shows the other four curves too.
            # Symmetric log scale: linear close to zero (below 1e-5), logarithmic above.
            ax.set_yscale('symlog',linthresh=1e-5)
            ax.set_ylim(bottom=0)
            ax.grid(alpha=.23)
        axes[row,1].legend(title=f'Activation ({SEED_NOTE})',frameon=False,fontsize=8,title_fontsize=8)

    fig.savefig(FIGURES/'d_activation_absolute_errors_t1_t2.pdf',bbox_inches='tight')
    plt.close(fig)
    with (RESULTS/'d_activation_rmse.csv').open('w',newline='',encoding='utf8') as f:
        writer=csv.writer(f)
        writer.writerow(['method','optimizer','learning_rate','lambda_train','activation',
                         'training_grid','iterations','seed','rmse_t1_101x',
                         'rmse_t2_101x','rmse_domain_11x101'])
        writer.writerows(rows)
    write_summary(RESULTS/'d_activation_rmse_summary.csv',
                  ['method','optimizer','learning_rate','activation','quantity'],groups)
    print('Saved figures/d_activation_absolute_errors_t1_t2.pdf, results/d_activation_rmse.csv '
          'and results/d_activation_rmse_summary.csv')
    return rows




def relu_profiles():
    """Plot the cached ReLU solutions at both comparison times.

    LLM-assisted level 4, ChatGPT GPT-6, 2026-11-21.
    Revised by Claude (Anthropic), 2026-11-29: all seeds (seed 1 thick).
    """
    FIGURES.mkdir(parents=True, exist_ok=True)
    x = np.linspace(0, 1, 401)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7),
                             sharey=True, constrained_layout=True)
    # enumerate(..., 1) counts from 1, giving t_1 and t_2 in the titles.
    for j, (ax, t) in enumerate(zip(axes, (part_b.T1, part_b.T2)), 1):
        points = jnp.asarray(np.column_stack((x, np.full_like(x, t))))
        ax.plot(x, exact_solution(x, t), color='black', linewidth=1.8,
                label='Analytical', zorder=4)
        for (mode, optimizer, gamma), color in zip(ACTIVATION_CONFIGS, ('#006837', '#66a61e')):
            fun = hard_u if mode == 'hard' else soft_u
            for seed in SEEDS:
                params = activation_weights(mode, 'relu', optimizer, gamma, seed)
                ax.plot(x, np.asarray(fun(params, points, 'relu')), color=color,
                        label=f'{mode.capitalize()} (ReLU)' if seed == SEED else None,
                        **seed_style(seed))
        ax.set(title=rf'$t_{j}={t:.3f}$', xlabel='Position $x$', xlim=(0, 1))
        ax.grid(alpha=.2)
    axes[0].set_ylabel('Temperature $u(x,t)$')
    axes[1].legend(frameon=False, fontsize=9, title=SEED_NOTE, title_fontsize=8)
    fig.savefig(FIGURES / 'd_relu_profiles_t1_t2.pdf', bbox_inches='tight')
    plt.close(fig)


def activation_max_error_over_time():
    """Plot the maximum absolute error over x as a function of time.

    Uses a common 101x101 evaluation grid and the cached activation-study
    models. One panel for hard constraints and one for soft constraints.
    LLM-assisted level 4, ChatGPT GPT-6, 2026-11-21.
    Revised by Claude (Anthropic), 2026-11-29: all seeds (seed 1 thick); seed column
    in the CSV.
    """
    FIGURES.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    x_eval = np.linspace(0, 1, 101)
    t_eval = np.linspace(0, part_b.T_STOP, 101)
    xx, tt = np.meshgrid(x_eval, t_eval, indexing='xy')
    reference = exact_solution(xx, tt)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2), constrained_layout=True, sharey=True)
    rows = []
    max_observed = 0.0
    for ax, (mode, optimizer, gamma) in zip(axes, ACTIVATION_CONFIGS):
        for activation in ACTIVATIONS:
            for seed in SEEDS:
                params = activation_weights(mode, activation, optimizer, gamma, seed)
                pred = predictions(params, mode, xx, tt, activation)
                # axis=1: maximum over x for every time, giving one value per time point.
                max_err = np.max(np.abs(pred - reference), axis=1)
                if mode == 'hard':
                    # Hard constraints satisfy u(x,0) = sin(pi*x) exactly.
                    # Suppress floating-point roundoff in the recorded value.
                    if max_err[0] > 1e-12:
                        raise AssertionError('Hard initial condition unexpectedly violated.')
                    max_err[0] = 0.0
                # Log axes cannot represent zero. Preserve zeros in the CSV,
                # but omit them from the drawn curve (no artificial error floor).
                # np.where(condition, a, b): the error where it is positive, otherwise NaN
                # (NaN points are simply not drawn).
                plot_err = np.where(max_err > 0, max_err, np.nan)
                max_observed = max(max_observed, float(np.max(max_err)))
                ax.plot(t_eval, plot_err, color=ACTIVATION_COLORS[activation],
                        label=PRETTY.get(activation, activation) if seed == SEED else None,
                        **seed_style(seed, faint=True))
                rows.append([mode, activation, seed, *max_err.tolist()])
        ax.set(title=f'{mode.capitalize()} constraints', xlabel='Time $t$',
               xlim=(0, part_b.T_STOP), yscale='log')
        ax.grid(alpha=.23, which='both')
    # Set the shared y-limits after both panels: preserve the soft ReLU curve.
    axes[0].set_ylim(1e-5, max_observed * 1.25)
    axes[0].set_ylabel(r'Max absolute error $E_{\max}(t)$')
    axes[1].legend(title=f'Activation ({SEED_NOTE})', frameon=False, fontsize=8, title_fontsize=8)
    # File name used by the report. Revised by Claude (Anthropic), 2026-11-22: renamed to match the report.
    fig.savefig(FIGURES/'d_activation_max_error_over_time_log.pdf', bbox_inches='tight')
    plt.close(fig)
    with (RESULTS/'d_activation_max_error_over_time.csv').open('w', newline='', encoding='utf8') as f:
        writer = csv.writer(f)
        # Column names t_0, t_1, ..., t_100 made with a list comprehension.
        writer.writerow(['method', 'activation', 'seed', *[f't_{i}' for i in range(len(t_eval))]])
        writer.writerows(rows)
    print('Saved figures/d_activation_max_error_over_time_log.pdf and results/d_activation_max_error_over_time.csv')
    return rows


# Which parts to run; the flags at the top of the file switch them on and off.
# rerun_all.py calls the functions directly instead.
def main():
    if RUN_PREVIOUS_FIGURES:
        scan()         # existing part c figures, unchanged
        long()
        compare()
    if RUN_ACTIVATION_STUDY:
        activation_study()
        relu_profiles()
    if RUN_MAX_ERROR_PLOT:
        activation_max_error_over_time()


# This block runs only when the file is started directly
# (python part_c.py), not when it is imported by another file.
if __name__ == '__main__':
    main()
