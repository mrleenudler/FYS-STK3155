"""5000-step 10x10 and 20x20 Adam/Momentum comparison for hard and soft.

LLM-assisted level 4, GPT-6, 2026-11-15. Eight runs with the revised initialization;
soft curves both use lambda=5. No analytical solution or other figures.
Revised by Claude (Anthropic), 2026-11-22: candidates chosen by the student
from the optimizer screening (optimizer_scan.py): Hard Momentum 0.01, Adam 0.003,
AdaGrad 0.1 (0.3 since 2026-11-29, see below); Soft Adam 0.001, Momentum 0.003. The main models (Hard Momentum
0.01, Soft Adam 0.001) are unchanged.
Revised by Claude (Anthropic), 2026-11-22: the validation cost (41x41 midpoint
grid, PDE + 5(IC + BC)) is also computed every VAL_EVERY iterations from the
weights along the path, and drawn with the training cost (light: training,
dark: validation). Training itself is unchanged.
Revised by Claude (Anthropic), 2026-11-29: every configuration is trained for each
seed in SEEDS (cache file per seed), the collocation layout (POINTS_ID) is stored
in the cache, results/c_optimizer_validation_summary.csv gives mean and SE over
the seeds, and the figure draws seed 1 thick and seeds 2-5 thin.
Revised by Claude (Anthropic), 2026-11-29, chosen by the student: Hard AdaGrad uses
gamma = 0.3, the lowest cost without spikes in the rerun optimizer screening. A diverged run is kept (NaN
results, counted as diverged in the summary) instead of stopping the script.
"""
# Explanatory comments for beginners added by Claude (Anthropic), 2026-12-13.
# The code itself is unchanged.
import csv
import json
from pathlib import Path
import jax
# Use 64-bit floating point numbers in JAX (JAX uses 32-bit by default).
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import matplotlib
# 'Agg' draws figures straight to files, without opening a window.
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from nn_week42 import create_layers, INIT_ID
from physics_model import SIZES, SEED, SEEDS, POINTS_ID, train_points, objective, components, validation_points
from optimizers_jax import make_trainer
from seed_stats import summary_row, SUMMARY_HEADER, seed_style, SEED_NOTE

# Path(__file__) is this file; .resolve().parent is the folder it lies in.
# "/" joins paths with pathlib, so CACHE is Code/cache/long.
ROOT=Path(__file__).resolve().parent
CACHE=ROOT/'cache'/'long'
RESULTS=ROOT/'results'
FIGURES=ROOT/'figures'
GRID=20
GRIDS=(10,20)
STEPS=5000
LAM=5.
VAL_LAM=LAM
VAL_EVERY=100
# The five configurations compared: (method, optimizer, learning rate gamma).
CONFIGS=(('hard','momentum',.01),('hard','adam',.003),('hard','adagrad',.3),
         ('soft','adam',.001),('soft','momentum',.003))
NAMES={'adam':'Adam','momentum':'Momentum','adagrad':'AdaGrad','rmsprop':'RMSProp'}


# Cache file name for one run, for example hard_momentum_0.01_seed1.npz
# (f-strings fill in the values; {rate:g} writes 0.01 rather than 0.010000).
# Runs on the 10x10 grid get the prefix "10x10_".
def file_path(mode,optimizer,rate,grid=GRID,seed=SEED):
    prefix = "" if grid == GRID else f"{grid}x{grid}_"
    return CACHE/f'{prefix}{mode}_{optimizer}_{rate:g}_seed{seed}.npz'


# Read a saved run from the cache. Returns None if there is no usable file, so
# that the caller trains the run instead.
def load(mode,optimizer,rate,grid=GRID,seed=SEED):
    path=file_path(mode,optimizer,rate,grid,seed)
    if not path.exists():return None
    # An .npz file is a zip of NumPy arrays, read here like a dictionary.
    # "with" closes the file automatically afterwards.
    with np.load(path,allow_pickle=False) as f:
        # The settings were stored as a JSON text string; json.loads turns it back
        # into a Python dictionary.
        rec=json.loads(str(f['record']))
        trace=np.asarray(f['trace'],dtype=float)
        if 'val_trace' not in f.files:
            return None  # cache from before validation curves were recorded
        val_trace=np.asarray(f['val_trace'],dtype=float)
        # Rebuild the list of (W, b) pairs: the arrays were stored in order as
        # param_0 (W1), param_1 (b1), param_2 (W2), ...
        weights=[(jnp.asarray(f[f'param_{2*i}']),jnp.asarray(f[f'param_{2*i+1}']))
                 for i in range(len(SIZES)-1)]
    # Only reuse the run if it was trained with the current initialization and
    # collocation-point layout.
    if rec.get('initialization') != INIT_ID or rec.get('points') != POINTS_ID:
        return None  # stale cache from a different initialization or point layout
    # assert stops the program with an error if the condition is False: a check
    # that the file really belongs to the requested configuration.
    assert rec['mode']==mode and rec['optimizer']==optimizer
    assert int(rec['grid'])==grid and int(rec['steps'])==STEPS and int(rec['seed'])==seed
    assert float(rec['learning_rate'])==rate
    if mode=='soft':assert float(rec['lambda_train'])==LAM
    return weights,trace,rec,val_trace


# Train one configuration for one seed and save it in the cache.
def train(mode,optimizer,gamma,grid,seed):
    """Train one configuration for one seed and save it in the cache."""
    # Initial weights drawn with a random generator seeded with "seed".
    initial=create_layers(SIZES,np.random.default_rng(seed))
    # loss(weights): the cost function on the training points (see physics_model).
    loss=objective(mode,train_points(grid),LAM)
    # make_trainer(...) builds the compiled training function, which is then called
    # right away with the initial weights and the learning rate. It returns the
    # final weights, the cost after every step (full), whether the run stayed
    # finite (alive), and the weights after every step (path).
    weights,full,alive,path=make_trainer(loss,optimizer,STEPS,return_path=True)(
        initial,jnp.asarray(gamma))
    # JAX computes in the background; this waits until the result is ready.
    jax.block_until_ready(weights)
    if not bool(alive):print(f'DIVERGED {grid} {mode} {optimizer} {gamma} seed {seed}',flush=True)
    full=np.asarray(full,dtype=float)
    # Keep the cost at step 1, every 20th step and the last step (np.r_ joins
    # the pieces into one array; np.unique sorts and removes duplicates).
    idx=np.unique(np.r_[0,np.arange(19,STEPS,20),STEPS-1])
    # Two columns: iteration number (counting from 1) and cost.
    trace=np.column_stack((idx+1,full[idx]))
    # Functions giving the three cost terms (PDE, IC, BC) on the training points
    # and on the 41x41 validation points; jax.jit compiles them before use.
    train_components=components(mode,train_points(grid))
    val_components=components(mode,validation_points(41))
    # map(float, ...) converts each of the three returned values to a Python float.
    a,b,c=map(float,jax.jit(train_components)(weights))
    av,bv,cv=map(float,jax.jit(val_components)(weights))
    # Validation cost along the path, every VAL_EVERY iterations.
    # val_cost(w) = validation PDE + lambda (IC + BC) for weights w. The inner
    # lambda receives the three terms because *val_components(w) unpacks the
    # returned triple into three arguments.
    val_cost=jax.jit(lambda w: (lambda p,i,b: p+VAL_LAM*(i+b))(*val_components(w)))
    # Evaluate the validation cost every VAL_EVERY (100) iterations ...
    val_idx=np.unique(np.r_[np.arange(VAL_EVERY-1,STEPS,VAL_EVERY),STEPS-1])
    # ... using the weights from the path at step k: tree_map(lambda p: p[k], path)
    # picks step k out of every stored weight array.
    val_trace=np.array([[k+1,float(val_cost(jax.tree_util.tree_map(lambda p: p[k],path)))]
                        for k in val_idx])
    # All settings and final cost terms, stored with the weights.
    rec=dict(initialization=INIT_ID,points=POINTS_ID,mode=mode,optimizer=optimizer,grid=grid,
             steps=STEPS,seed=seed,learning_rate=gamma,
             lambda_train=LAM if mode=='soft' else None,
             train_pde_mse=a,train_ic_mse=b,train_bc_mse=c,
             val_pde_mse=av,val_ic_mse=bv,val_bc_mse=cv)
    CACHE.mkdir(parents=True,exist_ok=True)
    # Save everything in one compressed .npz file. The **{...} part passes the
    # weight arrays as extra named arrays param_0, param_1, ...
    # (tree_leaves lists the arrays of the weight structure in order).
    np.savez_compressed(file_path(mode,optimizer,gamma,grid,seed),
                        record=json.dumps(rec),trace=trace,val_trace=val_trace,
                        **{f'param_{i}':np.asarray(w) for i,w in enumerate(
                            jax.tree_util.tree_leaves(weights))})


# Return the cached run, training it first if it is missing or out of date.
def get(mode,optimizer,gamma,grid=GRID,seed=SEED):
    """Cached run, trained first if missing or stale."""
    run=load(mode,optimizer,gamma,grid,seed)
    if run is None:
        print('NEW   ',grid,mode,optimizer,gamma,'seed',seed,flush=True)
        train(mode,optimizer,gamma,grid,seed)
        run=load(mode,optimizer,gamma,grid,seed)
    else:
        print('CACHED',grid,mode,optimizer,gamma,'seed',seed,flush=True)
    return run


def validation_cost(record):
    return record['val_pde_mse']+VAL_LAM*(record['val_ic_mse']+record['val_bc_mse'])


# Train or load every configuration, grid and seed. runs is a dictionary with
# keys (grid, method, optimizer, seed).
def main():
    for folder in (CACHE,RESULTS,FIGURES):folder.mkdir(parents=True,exist_ok=True)
    runs={}
    for grid in GRIDS:
        for mode,optimizer,gamma in CONFIGS:
            for seed in SEEDS:
                runs[grid,mode,optimizer,seed]=get(mode,optimizer,gamma,grid,seed)

    # Write the cost histories, one row per recorded iteration and seed.
    # csv.writer writes lists as comma-separated rows.
    with (RESULTS/'c_long_history.csv').open('w',newline='',encoding='utf8') as fp:
        wr=csv.writer(fp);wr.writerow(['mode','optimizer','learning_rate','iteration','cost','grid','seed'])
        for grid in GRIDS:
            for mode,opt,gamma in CONFIGS:
                for seed in SEEDS:
                    for iteration,cost in runs[grid,mode,opt,seed][1]:
                        wr.writerow([mode,opt,gamma,int(iteration),float(cost),grid,seed])
    with (RESULTS/'c_long_validation_history.csv').open('w',newline='',encoding='utf8') as fp:
        wr=csv.writer(fp);wr.writerow(['mode','optimizer','learning_rate','iteration','validation_cost','grid','seed'])
        for grid in GRIDS:
            for mode,opt,gamma in CONFIGS:
                for seed in SEEDS:
                    for iteration,val in runs[grid,mode,opt,seed][3]:
                        wr.writerow([mode,opt,gamma,int(iteration),float(val),grid,seed])
    with (RESULTS/'c_optimizer_validation.csv').open('w',newline='',encoding='utf8') as fp:
        wr=csv.writer(fp)
        wr.writerow(['method','optimizer','learning_rate','grid','iterations','seed','initialization',
                     'train_pde_mse','train_ic_plus_bc_mse','validation_pde_mse',
                     'validation_ic_plus_bc_mse','lambda_train','lambda_validation','validation_cost'])
        for grid in GRIDS:
            for mode,opt,gamma in CONFIGS:
                for seed in SEEDS:
                    r=runs[grid,mode,opt,seed][2]
                    wr.writerow([mode,opt,gamma,grid,STEPS,seed,INIT_ID,r['train_pde_mse'],
                                 r['train_ic_mse']+r['train_bc_mse'],r['val_pde_mse'],
                                 r['val_ic_mse']+r['val_bc_mse'],r['lambda_train'],VAL_LAM,
                                 validation_cost(r)])
    # Mean, SE, min and max over the seeds (see seed_stats.py).
    with (RESULTS/'c_optimizer_validation_summary.csv').open('w',newline='',encoding='utf8') as fp:
        wr=csv.writer(fp)
        wr.writerow(['method','optimizer','learning_rate','grid','quantity',*SUMMARY_HEADER])
        for grid in GRIDS:
            for mode,opt,gamma in CONFIGS:
                recs=[runs[grid,mode,opt,seed][2] for seed in SEEDS]
                for name,values in (('validation_cost',[validation_cost(r) for r in recs]),
                                    ('train_pde_mse',[r['train_pde_mse'] for r in recs])):
                    row=summary_row(values)
                    wr.writerow([mode,opt,gamma,grid,name,*row])
                    if name=='validation_cost':
                        print(f'{grid}x{grid} {mode} {opt}: validation cost = '
                              f'{row[1]:.4g} +- {row[2]:.2g} (SE, {row[0]} seeds)',flush=True)

    # Shared y-axis so the two panels can be compared directly.
    # Figure: two panels side by side sharing the y-axis.
    fig,axes=plt.subplots(1,2,figsize=(11,4.1),sharey=True,constrained_layout=True)
    # (light, dark) per optimizer: light = training, dark = validation
    colors={'adam':('#9cc3ec','#1f5fa8'),'momentum':('#f5b783','#b9560c'),
            'adagrad':('#9fd3ad','#24703a')}
    # zip pairs each panel (axis) with its method.
    for ax,mode in zip(axes,('hard','soft')):
        for m,opt,gamma in CONFIGS:
            if m!=mode:continue
            for seed in SEEDS:
                trace=runs[GRID,m,opt,seed][1]
                val=runs[GRID,m,opt,seed][3]
                first=seed==SEED
                ax.semilogy(trace[:,0],np.where(trace[:,1]>0,trace[:,1],np.nan),
                            label=f'{NAMES[opt]}, $\\gamma={gamma:g}$, training' if first else None,
                            # **seed_style(seed) passes the line width and transparency as keyword
                            # arguments: seed 1 thick, seeds 2-5 thin and lighter.
                            color=colors[opt][0],**seed_style(seed))
                ax.semilogy(val[:,0],val[:,1],
                            label=f'{NAMES[opt]}, $\\gamma={gamma:g}$, validation' if first else None,
                            color=colors[opt][1],**seed_style(seed))
        ax.set(title=f'{mode.capitalize()} constraints, 20×20, 5000 iterations',
               xlabel='Iteration',xlim=(0,STEPS),
               ylabel='PDE MSE' if mode=='hard' else 'PDE + 5(IC + BC) cost')
        ax.yaxis.set_tick_params(labelleft=True)
        ax.grid(alpha=.23)
        ax.legend(frameon=False,fontsize=8,title=SEED_NOTE,title_fontsize=8)
    fig.savefig(FIGURES/'c_long_convergence_20x20.pdf',bbox_inches='tight')
    plt.close(fig)
    print('Saved c_long_convergence_20x20.pdf')
    return runs


if __name__=='__main__':main()
