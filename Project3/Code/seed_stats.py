"""Summaries over seeds and the line style for seed curves.

LLM-assisted level 4, written by Claude (Anthropic), 2026-11-29.
Mean and standard error of the mean, SE = s/sqrt(n), with the sample standard
deviation s (ddof=1). Min and max are kept so that single failed runs are visible.
A run that diverged is stored as NaN: it is left out of the statistics and counted
in n_diverged.
"""
# Explanatory comments for beginners added by Claude (Anthropic), 2026-12-13.
# The code itself is unchanged.
import numpy as np

from physics_model import SEED


def summary(values):
    """Return n, mean, SE, min, max and the number of diverged (NaN) runs."""
    v = np.asarray(values, dtype=float)
    # np.isfinite is False for NaN and infinity; ~ flips True/False, so this counts
    # the runs that diverged.
    failed = int(np.sum(~np.isfinite(v)))
    # Keep only the finite values (boolean indexing).
    v = v[np.isfinite(v)]
    nan = float('nan')
    if len(v) == 0:
        # dict(n=0, ...) builds a dictionary, the same as {'n': 0, ...}.
        return dict(n=0, mean=nan, se=nan, min=nan, max=nan, diverged=failed)
    # ddof=1 gives the sample standard deviation s (divides by n - 1);
    # SE = s / sqrt(n). With a single value no SE can be computed (NaN).
    se = float(np.std(v, ddof=1) / np.sqrt(len(v))) if len(v) > 1 else nan
    return dict(n=len(v), mean=float(np.mean(v)), se=se,
                min=float(np.min(v)), max=float(np.max(v)), diverged=failed)


SUMMARY_HEADER = ['n_seeds', 'mean', 'se', 'min', 'max', 'n_diverged']


def summary_row(values):
    s = summary(values)
    return [s['n'], s['mean'], s['se'], s['min'], s['max'], s['diverged']]


def seed_style(seed, faint=False):
    """Seed 1 thick and opaque; the other seeds thin and lighter (transparent).

    faint=True makes seeds 2-5 fainter still, for crowded panels (revised by
    Claude (Anthropic), 2026-11-29, chosen by the student).
    """
    # The returned dictionary is passed to matplotlib's plot as keyword arguments
    # (plot(..., **seed_style(seed))). zorder decides which lines are drawn on top.
    if seed == SEED:
        return dict(linewidth=1.8, alpha=1.0, zorder=3)
    if faint:
        return dict(linewidth=0.6, alpha=0.18, zorder=2)
    return dict(linewidth=0.7, alpha=0.4, zorder=2)


SEED_NOTE = 'thick: seed 1, thin: seeds 2-5'
