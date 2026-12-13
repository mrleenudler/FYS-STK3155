"""PDE and conditions for FYS-STK3155 Project 3, Path A.

LLM-assisted level 4, GPT-6, 2026-11-15. Same hard trial function and
individually averaged soft terms as the previous program/lecture.
"""
# Explanatory comments for readers new to JAX added by Claude (Anthropic),
# 2026-12-13. The code itself is unchanged.
import numpy as np
import jax.numpy as jnp
from nn_week42 import network, d_dxk

# Network shape: 2 inputs (x, t), two hidden layers of 30 nodes, 1 output.
SIZES = (2, 30, 30, 1)
SEED = 1
# Seeds for the initialization in every reported experiment (chosen by the student
# before the runs). The screening scans use SEED only. Revised by Claude
# (Anthropic), 2026-11-29.
SEEDS = (1, 2, 3, 4, 5)
T_MAX = 0.5
# Identifies the collocation-point layout; stored in every cache so that runs
# trained on another layout are never reused. Revised by Claude (Anthropic),
# 2026-11-29: the PDE residual is now imposed on the whole grid, boundaries included.
POINTS_ID = 'pde_on_full_grid_v2'


def train_points(n, nt=None):
    """n points in x and nt in t (nt=n if not given), boundaries included.

    Revised by Claude (Anthropic), 2026-11-25: optional nt, so that x and t
    can have the same spacing (e.g. n=101, nt=51 gives dx = dt = 1/100).
    Revised by Claude (Anthropic), 2026-11-29, chosen by the student: the PDE
    points are the whole n x nt grid, boundaries included (previously only the
    interior). The equation holds up to the boundary, and the hard trial function
    fixes only the values there, not the derivatives. IC and BC points unchanged.
    """
    # "a if condition else b": use n points in t too, unless nt is given.
    nt = n if nt is None else nt
    xs, ts = np.linspace(0, 1, n), np.linspace(0, T_MAX, nt)
    # meshgrid makes every combination of x and t: xx[i, j] = xs[i], tt[i, j] = ts[j].
    xx, tt = np.meshgrid(xs, ts, indexing='ij')
    # ravel() flattens a 2D grid into a 1D list; column_stack puts x and t side by
    # side, giving one row (x, t) per grid point.
    pde = jnp.asarray(np.column_stack((xx.ravel(), tt.ravel())))
    # Initial-condition points (x, 0); zeros_like makes an array of zeros with the
    # same shape as xs.
    ic = jnp.asarray(np.column_stack((xs, np.zeros_like(xs))))
    # Boundary points (0, t) and (1, t).
    left = jnp.asarray(np.column_stack((np.zeros_like(ts), ts)))
    right = jnp.asarray(np.column_stack((np.ones_like(ts), ts)))
    return pde, ic, left, right


def validation_points(n=41):
    """PDE cell midpoints, plus IC and BC midpoints; separate from training."""
    # Cell midpoints: (i + 0.5)/n lies halfway between grid lines, so no
    # validation point coincides with a training point.
    xs = (np.arange(n) + .5)/n
    ts = T_MAX*(np.arange(n) + .5)/n
    xx, tt = np.meshgrid(xs, ts, indexing='ij')
    pde = jnp.asarray(np.column_stack((xx.ravel(), tt.ravel())))
    ic = jnp.asarray(np.column_stack((xs, np.zeros(n))))
    left = jnp.asarray(np.column_stack((np.zeros(n), ts)))
    right = jnp.asarray(np.column_stack((np.ones(n), ts)))
    return pde, ic, left, right


# Hard constraints, the trial function u = sin(pi x) + x(1 - x) t N(x, t).
# X[:, 0] is the x column and X[:, 1] the t column of the points.
def hard_u(params, X, activation='tanh'):
    x, t = X[:,0], X[:,1]
    return jnp.sin(jnp.pi*x) + x*(1-x)*t*network(params, X, activation)


# Soft constraints (PINN): the network output itself is the solution.
def soft_u(params, X, activation='tanh'):
    return network(params, X, activation)


def components(mode, pts, activation='tanh', solution=None):
    """PDE MSE, IC MSE, and sum of two separately averaged BC MSEs.

    Revised by Claude (Anthropic), 2026-11-26: optional solution(x, t) replaces
    the network, so the same derivatives and cost terms can be verified with
    the analytical solution (verify_pinn.py). Default behaviour is unchanged.
    """
    # Unpack the four point sets (PDE, IC, left and right boundary).
    pde, ic, left, right = pts
    # Choose the solution function for the method: hard_u or soft_u.
    solver = hard_u if mode == 'hard' else soft_u
    # u(params, X) is the candidate solution. In verify_pinn.py a known function
    # (the analytical solution) is passed as "solution" instead of the network.
    def u(params, X):
        if solution is not None:
            return solution(X[:,0], X[:,1])
        return solver(params, X, activation)
    # Automatic derivatives of u (see nn_week42.d_dxk): ut = du/dt and
    # uxx = d2u/dx2, both as functions of (params, points).
    ut, uxx = d_dxk(u, 1), d_dxk(d_dxk(u, 0), 0)

    # evaluate(params) returns the three cost terms for given network weights.
    # components() returns this function, and the training differentiates it.
    def evaluate(params):
        # Mean squared PDE residual (u_t - u_xx)^2 over the PDE points.
        pde_mse = jnp.mean((ut(params, pde) - uxx(params, pde))**2)
        # Hard conditions are identically zero and need not be computed.
        if mode == 'hard':
            return pde_mse, jnp.array(0.), jnp.array(0.)
        # Mean squared error of the initial condition u(x, 0) = sin(pi x) ...
        ic_mse = jnp.mean((u(params, ic) - jnp.sin(jnp.pi*ic[:,0]))**2)
        # ... and of the boundary conditions u(0, t) = u(1, t) = 0.
        bc_mse = jnp.mean(u(params, left)**2) + jnp.mean(u(params, right)**2)
        return pde_mse, ic_mse, bc_mse
    return evaluate


def objective(mode, pts, lam=5.0, activation='tanh', solution=None):
    # solution: see components (revised by Claude (Anthropic), 2026-11-26).
    terms = components(mode, pts, activation, solution)
    # loss(params) is the single number the optimizer minimizes:
    # Hard: the PDE term only. Soft: PDE + lambda (IC + BC).
    def loss(params):
        pde, ic, bc = terms(params)
        return pde if mode == 'hard' else pde + lam*(ic + bc)
    return loss


def exact_solution(x, t):
    return np.sin(np.pi*x)*np.exp(-np.pi**2*t)
