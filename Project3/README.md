# FYS-STK3155 Project 3, Path A: the heat equation with Forward Euler and neural networks

Author: andreand (University of Oslo). The report is `report/main.pdf`, the code is in `Code/`.

## Running the code

Install the packages from `requirements.txt` (JAX, NumPy, matplotlib, numba) in a
virtual environment. Run all commands from the `Code` folder (`cd Code`).
 
Bash (Linux, macOS):

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

PowerShell (Windows):

    python -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -r requirements.txt

If PowerShell refuses to run the activation script:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

Then, in either shell:

    python rerun_all.py --phase all
    python -m unittest test_initialization.py test_part_c.py -v

`rerun_all.py` writes every figure in the report to `Code/figures/` and every table to
`Code/results/`. Single studies run with `--phase verify`, `b`, `scan`, `optscan`, `lambda`,
`long`, `activation` or `architecture` (`activation` needs `long` first).

The trained models are included in `Code/cache/`, so a full run takes under a minute and
reproduces the reported numbers. Delete `Code/cache/` to retrain everything (about
an hour on a laptop). Retrained Soft (Adam) runs can then differ slightly on other
machines or library versions.

## Files in `Code`

| File | What it does | Writes |
|---|---|---|
| `rerun_all.py` | Runs every study below in order (`--phase all`), or one phase at a time | everything below |
| `physics_model.py` | The problem: Hard trial function, Soft (PINN) cost terms, training and validation points, analytical solution, seeds | (module) |
| `nn_week42.py` | Feed-forward network, initialization and derivatives with respect to the inputs, after the week 42 lecture notebook | (module) |
| `optimizers_jax.py` | Full-batch training with Adam, Momentum, RMSProp and AdaGrad | (module) |
| `seed_stats.py` | Mean, SE, min and max over the seeds; line style for seed curves | (module) |
| `part_b.py` | Part b: Forward Euler for dx = 1/10 and 1/100, errors against the analytical solution, time-step comparison | `b_profiles.pdf`, `b_absolute_error.pdf`, `b_max_error_by_dx.pdf`, `b_errors.csv`, `b_time_step_comparison.csv/.txt` |
| `verify_pinn.py` | Verification: the analytical solution through the network derivatives and cost functions, and the untrained Hard trial function at the initial and boundary conditions | printed output |
| `scan_adam.py` | Part c: Adam learning-rate scan on 10x10, 20x20 and 50x50 grids | `c_scan_convergence.pdf`, `c_scan_history.csv` |
| `optimizer_scan.py` | Part c: optimizer screening (Adam, RMSProp, AdaGrad, Momentum) | `c_optimizer_scan.pdf`, `c_optimizer_scan.csv` |
| `lambda_scan.py` | Part c: penalty weight lambda for the Soft cost | `c_lambda_validation.csv` |
| `long_runs.py` | Part c: 5000-iteration comparison of the selected optimizers, training and validation cost, all seeds | `c_long_convergence_20x20.pdf`, `c_long_history.csv`, `c_long_validation_history.csv`, `c_optimizer_validation(_summary).csv` |
| `part_c.py` | Part c: errors against the analytical and Euler solutions; part d: activation study | `c_analytic_absolute_errors_t1_t2.pdf`, `c_domain_rmse(_summary).csv`, `c_analytic_t1_t2_*.csv`, `d_activation_absolute_errors_t1_t2.pdf`, `d_relu_profiles_t1_t2.pdf`, `d_activation_max_error_over_time_log.pdf`, `d_activation_*.csv` |
| `architecture_study.py` | Part d: layers and nodes at a fixed budget, varying budget, denser collocation grid, more iterations | `e_architecture_rmse.csv`, `e_budget_rmse.csv`, `e_collocation_rmse.csv`, `e_iterations_rmse.csv` and their `_summary.csv` files |
| `test_initialization.py` | Tests: the initialization protocol, and that the cached models match the code | (test output) |
| `test_part_c.py` | Tests: training points, cached long runs and activation results for all seeds, and the verification | (test output) |

## Result files

Each CSV file has one row per seed (seeds 1 to 5). The matching `*_summary.csv` gives
the number of seeds, mean, standard error, minimum and maximum, and the number of
diverged and collapsed runs. The screening scans (`c_scan_history`, `c_optimizer_scan`,
`c_lambda_validation`) use seed 1 only.

Every code file states its LLM use (ChatGPT, Claude) in its docstring.
