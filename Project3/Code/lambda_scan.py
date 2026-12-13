"""Penalty-weight experiment used for the report's lambda table (NO FIGURES).

LLM-assisted level 4 (ChatGPT GPT-6, 2026-11-15). Soft Adam,
10x10, 1000 steps, rate .001, lambda in (0,1,2,5,10,20).
Trained results are cached in cache/lambda/ and reused when the initialization
matches; otherwise that lambda is retrained.
Revised by Claude (Anthropic), 2026-11-22: create the cache folder; correct this docstring.
Revised by Claude (Anthropic), 2026-11-29: the collocation layout (POINTS_ID) is stored
in the cache and checked; a screening scan, so one seed (SEED) only.
"""
import csv
# Explanatory comments for beginners added by Claude (Anthropic), 2026-12-13.
# The code itself is unchanged.
import json
from pathlib import Path
import jax
# Use 64-bit floating point numbers in JAX (JAX uses 32-bit by default).
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
from nn_week42 import create_layers, INIT_ID
from physics_model import SIZES, SEED, POINTS_ID, train_points, validation_points, components, objective
from optimizers_jax import make_trainer

# Path(__file__).resolve().parent is the folder this file lies in; "/" joins
# paths with pathlib.
ROOT=Path(__file__).resolve().parent
CACHE=ROOT/'cache'/'lambda'
RESULTS=ROOT/'results'
LAMBDAS=(0.,1.,2.,5.,10.,20.)
GRID=10
STEPS=1000
RATE=.001


def main():
    RESULTS.mkdir(exist_ok=True)
    CACHE.mkdir(parents=True,exist_ok=True)
    rows=[]
    for lam in LAMBDAS:
        # glob finds the cache files whose names match the pattern ("*" = anything).
        matches=list(CACHE.glob(f'lambda_{lam:g}_*.npz'))
        current=[]
        for match in matches:
            # An .npz file is a zip of NumPy arrays, read like a dictionary; json.loads
            # turns the stored settings text back into a dictionary.
            with np.load(match,allow_pickle=False) as f:
                old=json.loads(str(f['record']))
            # Only use cache files made with the current initialization and point layout.
            if old.get('initialization') == INIT_ID and old.get('points') == POINTS_ID:
                current.append(old)
        if len(current)>1:
            raise ValueError(f'Duplicate current-initialization lambda cache for {lam}')
        if current:
            old=current[0]
            row=dict(lambda_=lam,pde_mse=old['val_pde_mse'],
                     ic_plus_bc_mse=old['val_ic_plus_bc'])
            print('CACHED lambda',lam)
        else:
            print('NEW lambda',lam)
            initial=create_layers(SIZES,np.random.default_rng(SEED))
            # Soft cost with this lambda on the 10x10 grid (see physics_model.py) and the
            # compiled Adam training loop (see optimizers_jax.py), trained right away.
            train=make_trainer(objective('soft',train_points(GRID),lam),'adam',STEPS)
            weights,history,alive=train(initial,jnp.asarray(RATE))
            # JAX computes in the background; wait until the result is ready.
            jax.block_until_ready(weights)
            if not bool(alive):raise RuntimeError(f'Diverged lambda {lam}')
            # The three cost terms on the validation points for the trained weights;
            # map(float, ...) turns each into a Python float.
            pde,ic,bc=map(float,components('soft',validation_points(41))(weights))
            row=dict(lambda_=lam,pde_mse=pde,ic_plus_bc_mse=ic+bc)
            # Save the settings and validation results as a JSON text inside an .npz file.
            np.savez_compressed(CACHE/f'lambda_{lam:g}_new.npz',
                                record=json.dumps(dict(initialization=INIT_ID,points=POINTS_ID,lambda_value=lam,grid=GRID,steps=STEPS,
                                seed=SEED,optimizer='adam',learning_rate=RATE,
                                val_pde_mse=pde,val_ic_plus_bc=ic+bc)))
        rows.append(row)
    with (RESULTS/'c_lambda_validation.csv').open('w',newline='',encoding='utf8') as f:
        # Two statements on one line, separated by ";".
        w=csv.writer(f);w.writerow(['lambda','val_pde_mse','val_ic_plus_bc_mse'])
        # One CSV row per lambda, made with a generator expression.
        w.writerows([row['lambda_'],row['pde_mse'],row['ic_plus_bc_mse']] for row in rows)
    return rows


# Runs main() only when the file is started directly, not when imported.
if __name__=='__main__':main()
