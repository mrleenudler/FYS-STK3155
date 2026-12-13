"""Project 3, Path A, part b: the explicit Forward Euler scheme.

LLM-assisted
------------
Tool: ChatGPT (GPT-6, OpenAI, November 2026).
Role: Wrote and revised the whole file (level 4), based on the student's
      choices of grid sizes, time steps, evaluation times, error measures,
      plots and which experiments to include in the analysis.
Reuse: The idea of keeping figures/ and results/ follows Project 2
       (main_slettes.py, previously LLM-assisted by Claude).
       No Project 2 numerical solver or neural-network code is imported.
Revised by Claude (Anthropic), 2026-11-28: figure labels use $\Delta x$ instead of dx.
Verification: Results are compared with the analytical solution at
              common, discrete time-grid points. No interpolation is used.
              No separate unit-test suite was requested.
All functions in this file are LLM-assisted, as described above.
"""

# Explanatory comments for beginners added by Claude (Anthropic), 2026-12-13.
# The code itself is unchanged.
import csv
import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
# numba is a package that compiles ordinary Python loops to fast machine code
# (see @njit below).
from numba import njit


# ================================================================
# 1. Experiment settings
# ================================================================

# N is the number of intervals in the rod, so dx = 1/N.
N_VALUES = [10, 20, 50, 100, 200, 500, 1000]

# ratio is a short name for dt/(dx**2). Stability requires ratio <= 0.5.
MAIN_RATIO = 0.05       # One tenth of the stability limit
LIMIT_RATIO = 0.5       # Exactly at the stability limit
LIMIT_N_VALUES = [10, 100]

T_STOP = 0.5

# Desired times, where the ANALYTICAL maximum is 0.6 and 0.05.
# Solving exp(-pi^2 t) = 0.6 for t gives t = -ln(0.6)/pi^2 (same for 0.05).
T1_TARGET = -math.log(0.6) / math.pi**2
T2_TARGET = -math.log(0.05) / math.pi**2

# We do NOT interpolate between time steps. All experiments (including the
# stability-limit comparison) must be evaluated at the SAME discrete times.
# The largest time step is the one for N=10 at the stability limit: 0.005.
# Every other time step in this project divides that time step exactly.
# The largest time step used anywhere. Every other time step divides it, so all
# runs share the time points that are multiples of COMMON_DT.
COMMON_DT = max(
    [MAIN_RATIO / n**2 for n in N_VALUES]
    + [LIMIT_RATIO / n**2 for n in LIMIT_N_VALUES]
)

# Round each desired time UP to the next common time-grid point.
# math.ceil rounds up to the nearest whole number of COMMON_DT steps.
T1 = math.ceil(T1_TARGET / COMMON_DT) * COMMON_DT
T2 = math.ceil(T2_TARGET / COMMON_DT) * COMMON_DT

# Only used if the optional instability experiment is switched on.
UNSTABLE_RATIOS = [0.6, 2.0]
UNSTABLE_N = 100

# Save outputs beside this Python file, not in an arbitrary working folder.
BASE_FOLDER = Path(__file__).resolve().parent
FIGURE_FOLDER = BASE_FOLDER / "figures"
RESULT_FOLDER = BASE_FOLDER / "results"


# ================================================================
# 2. Analytical solution -- never used inside Forward Euler
# ================================================================

def exact_solution(x, t):
    """Return exp(-pi**2*t)*sin(pi*x). LLM-assisted; see file header."""
    return np.exp(-math.pi**2 * t) * np.sin(math.pi * x)


# ================================================================
# 3. Forward Euler calculation
# ================================================================

# Numba compiles the loops so that N=1000 is practical (10 million steps).
# Apart from this decorator, the function uses normal Python loop syntax.
# @njit compiles the function with numba the first time it is called;
# cache=True stores the compiled version on disk for later runs.
@njit(cache=True)
def forward_euler(initial, ratio, steps, step_t1, step_t2):
    """Update all interior points; save the two requested steps. LLM-assisted."""
    old = initial.copy()   # Temperatures at time step j
    new = initial.copy()   # Temperatures at time step j+1

    at_t1 = initial.copy()
    at_t2 = initial.copy()

    for j in range(1, steps + 1):
        # The endpoints are always zero. Update the interior only.
        for i in range(1, len(old) - 1):
            # Same formula as derived in part a).
            new[i] = old[i] + ratio * (
                old[i - 1] - 2 * old[i] + old[i + 1]
            )

        # Save the whole grid only when reaching these exact time steps.
        # No interpolation or approximation of the requested time is used.
        if j == step_t1:
            at_t1 = new.copy()
        if j == step_t2:
            at_t2 = new.copy()

        # Reuse the arrays: what was 'new' is now the current state.
        # Swap the two arrays (no copying): the new temperatures become the old ones
        # for the next step, and the old array is overwritten in the next step.
        old, new = new, old

    return at_t1, at_t2



@njit(cache=True)
def forward_euler_snapshots(initial, ratio, steps_per_snapshot, n_snapshots):
    """Return temperatures at equally spaced time indices, including t=0.

    Same Forward Euler update as forward_euler(), with stored intermediate
    snapshots rather than only the two times of part b).
    LLM-assisted level 4, ChatGPT GPT-6, 2026-11-15.
    """
    old = initial.copy()
    new = initial.copy()
    # np.empty makes an array without filling it; every row is set below.
    out = np.empty((n_snapshots, len(initial)), dtype=np.float64)
    out[0] = old
    total_steps = steps_per_snapshot * (n_snapshots - 1)
    for j in range(1, total_steps + 1):
        for i in range(1, len(old) - 1):
            new[i] = old[i] + ratio * (
                old[i - 1] - 2 * old[i] + old[i + 1]
            )
        old, new = new, old
        # % is the remainder after division: every steps_per_snapshot steps, store
        # the temperatures. // is division rounded down (the snapshot number).
        if j % steps_per_snapshot == 0:
            out[j // steps_per_snapshot] = old
    return out


def run_simulation(n, ratio):
    """Solve once and measure errors against the analytical solution. LLM-assisted."""
    dx = 1 / n
    dt = ratio * dx**2
    steps = round(T_STOP / dt)

    # Find the integer step numbers for the SAME t1 and t2 in every run.
    step_t1 = round(T1 / dt)
    step_t2 = round(T2 / dt)
    # math.isclose checks that step_t1 * dt equals T1 up to 1e-11, i.e. that t1
    # lies exactly on this run's time grid.
    if not math.isclose(step_t1 * dt, T1, rel_tol=0, abs_tol=1e-11):
        raise ValueError("t1 is not on this time grid")
    if not math.isclose(step_t2 * dt, T2, rel_tol=0, abs_tol=1e-11):
        raise ValueError("t2 is not on this time grid")
    if step_t2 > steps:
        raise ValueError("Stop time is before t2")

    # N intervals have N+1 points, including x=0 and x=1.
    x = np.linspace(0, 1, n + 1)
    initial = np.sin(math.pi * x)
    initial[0] = 0.0
    initial[-1] = 0.0

    start = time.perf_counter()
    u1, u2 = forward_euler(initial, ratio, steps, step_t1, step_t2)
    elapsed = time.perf_counter() - start

    # np.abs gives the absolute error at every grid point.
    error1 = np.abs(u1 - exact_solution(x, T1))
    error2 = np.abs(u2 - exact_solution(x, T2))

    # Use a dictionary to keep the data from one run together.
    return {
        "n": n, "x": x, "dx": dx, "dt": dt, "ratio": ratio,
        "steps": steps, "step_t1": step_t1, "step_t2": step_t2,
        "seconds": elapsed,
        "u1": u1, "u2": u2, "error1": error1, "error2": error2,
        "max1": float(np.max(error1)), "max2": float(np.max(error2)),
    }


# ================================================================
# 4. Optional experiment: stability outside the permitted range
# ================================================================

def unstable_experiment(ratio, initial_shape):
    """Return the largest |u| for up to 300 unstable steps. LLM-assisted."""
    x = np.linspace(0, 1, UNSTABLE_N + 1)

    if initial_shape == "sin":
        old = np.sin(math.pi * x)
    else:
        # Different initial condition; NOT compared to our analytical solution.
        old = np.abs(np.sin(2 * math.pi * x))

    old[0] = 0
    old[-1] = 0
    maxima = [float(np.max(np.abs(old)))]

    for j in range(300):
        new = old.copy()
        for i in range(1, len(old) - 1):
            new[i] = old[i] + ratio * (
                old[i - 1] - 2 * old[i] + old[i + 1]
            )
        old = new

        largest = float(np.max(np.abs(old)))
        maxima.append(largest)
        if not np.isfinite(largest) or largest > 1e8:
            break

    return maxima


def plot_unstable_experiments():
    """Optional figure, not used in the submitted analysis. LLM-assisted."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    for panel, ratio in enumerate(UNSTABLE_RATIOS):
        ax = axes[panel]
        for shape in ["sin", "abs_sin"]:
            maxima = unstable_experiment(ratio, shape)
            name = "sin(pi*x)" if shape == "sin" else "|sin(2*pi*x)|"
            ax.semilogy(maxima, label=name)
        ax.set_title(f"dt/dx² = {ratio}")
        ax.set_xlabel("Time step")
        ax.set_ylabel("Largest absolute temperature")
        ax.legend()

    fig.tight_layout()
    fig.savefig(FIGURE_FOLDER / "b_optional_unstable.pdf")
    plt.close(fig)


# ================================================================
# 5. Figures for part b
# ================================================================

def create_figures(main_runs):
    """Create the requested profile, error and convergence figures. LLM-assisted."""

    # Figure 1: analytical and numerical solutions at t1 and t2.
    # The dashed N=100 line lies almost on the analytical line.
    # Drawing it last means that the dashed parts remain visible.
    x_fine = np.linspace(0, 1, 500)
    # plt.subplots(1, 2) makes a figure with two panels side by side; sharey=True
    # gives them the same y-axis.
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)

    for panel, t in enumerate([T1, T2]):
        ax = axes[panel]
        ax.plot(x_fine, exact_solution(x_fine, t), "k-",
                linewidth=1.8, label="Analytical", zorder=1)

        # Coarse grid: show all points as hollow circles, without a line.
        coarse = main_runs[10]
        u_coarse = coarse["u1"] if panel == 0 else coarse["u2"]
        ax.plot(coarse["x"], u_coarse, linestyle="None", marker="o",
                markerfacecolor="none", markeredgecolor="tab:blue",
                markeredgewidth=1.4, markersize=6,
                # r"..." is a raw string, so that LaTeX commands like \Delta are not read as
                # Python escape codes.
                label=r"$\Delta x = 1/10$", zorder=4)

        # Finer grid: orange dashed line, drawn on top of the black line.
        fine = main_runs[100]
        u_fine = fine["u1"] if panel == 0 else fine["u2"]
        ax.plot(fine["x"], u_fine, "--", color="tab:orange",
                linewidth=2, label=r"$\Delta x = 1/100$", zorder=3)

        ax.set_title(f"t{panel + 1} = {t:.5f}")
        ax.set_xlabel("x")
        ax.set_ylabel("Temperature")
        ax.legend()

    fig.tight_layout()
    fig.savefig(FIGURE_FOLDER / "b_profiles.pdf")
    plt.close(fig)

    # Figure 2: ONE figure with THREE panels, one for each grid size.
    # Every panel compares t1 with t2 on the SAME ordinary (not log) y-axis.
    # The panels have different numeric y-ranges because the error sizes
    # differ by orders of magnitude. Otherwise N=1000 would look flat.
    grid_sizes = [10, 100, 1000]
    dark_colors = ["tab:blue", "tab:orange", "tab:green"]
    light_colors = ["#91c0ee", "#ffc38e", "#91d6aa"]

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharex=True)

    for panel in range(3):
        n = grid_sizes[panel]
        run = main_runs[n]
        ax = axes[panel]

        ax.plot(run["x"], run["error1"], color=dark_colors[panel],
                label="t1", linewidth=2)
        ax.plot(run["x"], run["error2"], color=light_colors[panel],
                label="t2", linewidth=2)
        # rf"..." is a raw f-string: both LaTeX and {n} work.
        ax.set_title(rf"$\Delta x = 1/{n}$")
        ax.set_xlabel("x")
        ax.set_ylabel("Absolute error")
        ax.set_ylim(bottom=0)
        # Write the y-axis numbers in scientific notation (for example 1e-4).
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
        ax.legend()

    fig.tight_layout()
    fig.savefig(FIGURE_FOLDER / "b_absolute_error.pdf")
    plt.close(fig)

    # Figure 3: maximal error for ALL seven dx values, at t1 and t2.
    dx_values = [main_runs[n]["dx"] for n in N_VALUES]
    max_t1 = [main_runs[n]["max1"] for n in N_VALUES]
    max_t2 = [main_runs[n]["max2"] for n in N_VALUES]

    # Fit a straight line to log(error) versus log(dx).
    # Its slope is the exponent p in the relation: error ~ dx**p.
    # np.polyfit(x, y, 1) fits a straight line y = a x + b and returns [a, b];
    # [0] takes the slope a.
    slope1 = np.polyfit(np.log(dx_values), np.log(max_t1), 1)[0]
    slope2 = np.polyfit(np.log(dx_values), np.log(max_t2), 1)[0]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.loglog(dx_values, max_t1, "o-", label=f"t1 (slope = {slope1:.3f})")
    ax.loglog(dx_values, max_t2, "o-", label=f"t2 (slope = {slope2:.3f})")
    ax.set_xlabel(r"Grid spacing ($\Delta x$)")
    ax.set_ylabel("Maximum absolute error")
    ax.set_title(r"Maximum error vs. $\Delta x$ (log-log)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURE_FOLDER / "b_max_error_by_dx.pdf")
    plt.close(fig)

    print(f"\nLog-log slope: t1 = {slope1:.3f}, t2 = {slope2:.3f}")


# ================================================================
# 6. Run experiments and save numeric results
# ================================================================

def main():
    """Run experiments, write tables, and create figures. LLM-assisted."""
    FIGURE_FOLDER.mkdir(exist_ok=True)
    RESULT_FOLDER.mkdir(exist_ok=True)

    print(f"Target times: t1={T1_TARGET:.6f}, t2={T2_TARGET:.6f}")
    print(f"Common discrete times: t1={T1:.6f}, t2={T2:.6f}")
    print(f"All grids align every {COMMON_DT:g} time units; no interpolation.")

    # Compile Numba once before measuring the timing of any real run.
    # Call the function once on a tiny input, so that numba's compilation time is
    # not included in the timing of the real runs.
    forward_euler(np.zeros(3), MAIN_RATIO, 1, 1, 1)

    main_runs = {}
    for n in N_VALUES:
        run = run_simulation(n, MAIN_RATIO)
        main_runs[n] = run
        # {run['steps']:>10,d} writes the integer right-aligned in 10 characters with
        # thousands separators; {...:.4e} gives scientific notation with 4 decimals.
        print(f"N={n:4d}: steps={run['steps']:>10,d}, "
              f"max error t1={run['max1']:.4e}, "
              f"t2={run['max2']:.4e}, "
              f"time={run['seconds']:.3f} s")

    # These extra runs compare dt/dx² = 0.05 and 0.5 at the same dx.
    limit_runs = {}
    for n in LIMIT_N_VALUES:
        limit_runs[n] = run_simulation(n, LIMIT_RATIO)

    # Save the main experimental data for tables in the report.
    # Open the file for writing; "with" closes it automatically afterwards.
    # newline="" is needed by the csv module to avoid blank lines on Windows.
    with (RESULT_FOLDER / "b_errors.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["N", "dx", "ratio", "dt", "steps", "seconds",
                         "max_error_t1", "max_error_t2",
                         "relative_error_t1", "relative_error_t2"])
        for n in N_VALUES:
            run = main_runs[n]
            # The exact maximum is exp(-pi**2*T1) and exp(-pi**2*T2).
            writer.writerow([n, run["dx"], run["ratio"], run["dt"],
                             run["steps"], run["seconds"], run["max1"],
                             run["max2"], run["max1"] / math.exp(-math.pi**2*T1),
                             run["max2"] / math.exp(-math.pi**2*T2)])

    # Small comparison: a text table instead of the former fourth PDF figure.
    lines = ["Maximum absolute error at two time step ratios:",
             "N      ratio      dt          error at t1       error at t2"]
    with (RESULT_FOLDER / "b_time_step_comparison.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["N", "dx", "ratio", "dt", "max_error_t1", "max_error_t2"])
        for n in LIMIT_N_VALUES:
            for run in [main_runs[n], limit_runs[n]]:
                writer.writerow([n, run["dx"], run["ratio"], run["dt"],
                                 run["max1"], run["max2"]])
                # {...:<6d} writes the value left-aligned in 6 characters (table layout).
                lines.append(f"{n:<6d} {run['ratio']:<10g} {run['dt']:<11.4g} "
                             f"{run['max1']:<17.5g} {run['max2']:.5g}")

    # write_text writes the whole text to the file at once; "\n".join puts a line
    # break between the lines.
    (RESULT_FOLDER / "b_time_step_comparison.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    create_figures(main_runs)

    # The instability experiment was investigated, but is NOT used in the
    # analysis. Uncomment only if you want to regenerate its graph.
    # plot_unstable_experiments()

    print("\nFinished. Figures: figures/ ; results: results/")


# This block runs only when the file is started directly
# (python part_b.py), not when it is imported by another file.
if __name__ == "__main__":
    main()
