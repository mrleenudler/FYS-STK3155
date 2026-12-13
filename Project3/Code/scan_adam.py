"""Original six-panel Adam scan: hard/soft × 10,20,50 grids × four rates.

LLM-assisted level 4, GPT-6, 2026-11-15. Loss traces are cached in
cache/scan/ and reused when the settings and initialization match;
otherwise the run is retrained. Soft runs use lambda=5.
Revised by Claude (Anthropic), 2026-11-22: corrected this docstring.
Revised by Claude (Anthropic), 2026-11-28: legend shows the learning rate as gamma.
Revised by Claude (Anthropic), 2026-11-29: the collocation layout (POINTS_ID) is stored
in the cache and checked; a screening scan, so one seed (SEED) only.
No analytic temperatures enter training or this plot.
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
from physics_model import SIZES, SEED, POINTS_ID, train_points, objective
from optimizers_jax import make_trainer

# Path(__file__).resolve().parent is the folder this file lies in; "/" joins
# paths with pathlib.
ROOT = Path(__file__).resolve().parent
CACHE = ROOT/'cache'/'scan'
FIGURES = ROOT/'figures'
RESULTS = ROOT/'results'
GRIDS = (10, 20, 50)
RATES = (.001, .003, .01, .03)
STEPS = 1200
SOFT_LAMBDA = 5.


# Read a saved cost trace from the cache; None means "not there, train it".
def trace_from_cache(mode, n, rate):
    path = CACHE/f'{mode}_{n}x{n}_adam_{rate:g}.npz'
    if not path.exists():
        return None
    # An .npz file is a zip of NumPy arrays, read like a dictionary; json.loads
    # turns the stored settings text back into a dictionary.
    with np.load(path,allow_pickle=False) as loaded:
        record=json.loads(str(loaded['record']))
        trace=np.asarray(loaded['trace'], dtype=float)
    if record.get('initialization') != INIT_ID or record.get('points') != POINTS_ID:
        return None  # re-train under the current initialization and point layout
    # assert stops with an error if the file does not belong to this configuration.
    assert (record['mode']==mode and record['grid']==n
            and record['gamma']==rate and record['steps']==STEPS
            and record['optimizer']=='adam' and record['seed']==SEED)
    if mode=='soft': assert record['lam']==SOFT_LAMBDA
    return trace


def main():
    CACHE.mkdir(parents=True,exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    # The same initial weights (seed 1) for every run, so only grid, method and
    # learning rate differ.
    initial=create_layers(SIZES,np.random.default_rng(SEED))
    all_traces={}
    for n in GRIDS:
        for mode in ('hard','soft'):
            # List comprehension: the learning rates that are not in the cache yet.
            missing=[lr for lr in RATES if trace_from_cache(mode,n,lr) is None]
            if missing:
                print(f'NEW {mode} grid {n}: {missing}', flush=True)
                # The cost function on the n x n training grid (see physics_model.py) and the
                # training loop with Adam (see optimizers_jax.py).
                cost=objective(mode,train_points(n),SOFT_LAMBDA)
                trained=make_trainer(cost,'adam',STEPS)
                # Compile once per grid/mode, reuse for different learning rates.
                # .lower(...).compile() compiles the training loop in advance for inputs of
                # this shape; the compiled version is then called once per learning rate.
                compiled=trained.lower(initial,jnp.asarray(.001)).compile()
                for lr in missing:
                    weights,full,alive=compiled(initial,jnp.asarray(lr))
                    # JAX computes in the background; wait until the result is ready.
                    jax.block_until_ready(weights)
                    if not bool(alive):
                        print(f'WARNING: diverged {mode} {n} gamma={lr}')
                    losses=np.asarray(full,dtype=float)
                    # Keep the cost at step 1, every 20th step and the last step (np.r_ joins the
                    # pieces; np.unique sorts and removes duplicates).
                    idx=np.unique(np.r_[0,np.arange(19,STEPS,20),STEPS-1])
                    trace=np.column_stack((idx+1,losses[idx]))
                    rec=dict(initialization=INIT_ID,points=POINTS_ID,mode=mode,grid=n,gamma=lr,lam=SOFT_LAMBDA if mode=='soft' else None,
                             steps=STEPS,seed=SEED,optimizer='adam',origin='Recomputed with lax.scan')
                    # Save settings and cost trace in one compressed .npz file.
                    np.savez_compressed(CACHE/f'{mode}_{n}x{n}_adam_{lr:g}.npz',
                                        record=json.dumps(rec),trace=trace)
            for rate in RATES:
                all_traces[mode,n,rate]=trace_from_cache(mode,n,rate)
                print('CACHED',mode,n,rate,flush=True)

    with (RESULTS/'c_scan_history.csv').open('w',newline='',encoding='utf8') as fp:
        # Two statements on one line, separated by ";".
        wr=csv.writer(fp);wr.writerow(['mode','grid','learning_rate','iteration','loss'])
        for (mode,n,rate),trace in all_traces.items():
            # One CSV row per recorded iteration; "for i, v in trace" runs through the
            # rows (iteration, cost) of the trace.
            wr.writerows((mode,n,rate,int(i),float(v)) for i,v in trace)

    # 2 x 3 panels: rows = method, columns = grid size.
    fig, axes=plt.subplots(2,3,figsize=(11.4,6),sharex=True,constrained_layout=True)
    for row,mode in enumerate(('hard','soft')):
        for col,n in enumerate(GRIDS):
            ax=axes[row,col]
            for rate in RATES:
                trace=all_traces[mode,n,rate]
                # Log scale on the y-axis; values that are not positive are replaced by NaN
                # (not drawn).
                ax.semilogy(trace[:,0],np.where(trace[:,1]>0,trace[:,1],np.nan),
                            label=rf'$\gamma={rate:g}$',linewidth=1.5)
            ax.set_title(f'{mode.capitalize()}, {n}×{n}')
            ax.set_xlabel('Adam iteration')
            if col==0:
                ax.set_ylabel('PDE MSE' if mode=='hard' else 'Weighted total cost')  # revised by Claude (Anthropic), 2026-11-29
    # Take the legend entries from the first panel and draw one shared legend
    # below all panels.
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=4,frameon=False)
    fig.savefig(FIGURES/'c_scan_convergence.pdf',bbox_inches='tight')
    plt.close(fig)
    print('Saved c_scan_convergence.pdf (6 panels, soft lambda=5)')
    return all_traces


# Runs main() only when the file is started directly, not when imported.
if __name__=='__main__':main()
