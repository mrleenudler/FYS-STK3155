"""Verification of the PINN residual and cost function with the analytical solution.

LLM-assisted level 4, written by Claude (Anthropic), 2026-11-26.
The analytical solution u = exp(-pi^2 t) sin(pi x) is inserted in place of the
network, and passed through the same automatic differentiation (nn_week42.d_dxk)
and the same cost functions (physics_model.components/objective) as in training.
The residual u_t - u_xx and every cost term must then vanish to rounding error.
The analytical solution does not depend on the network, so no architecture is involved.
Revised by Claude (Anthropic), 2026-11-26: second check, the hard trial function with
random, untrained weights must satisfy the initial and boundary conditions exactly.
Run with: python verify_pinn.py
"""
# Explanatory comments for beginners added by Claude (Anthropic), 2026-12-13.
# The code itself is unchanged.
import jax
# Use 64-bit floating point numbers in JAX (JAX uses 32-bit by default).
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np

from nn_week42 import d_dxk, create_layers, network
from physics_model import T_MAX, SIZES, SEED, train_points, components, objective, hard_u

TOLERANCE = 1e-10
LAMBDA = 5.0


def analytical(x, t):
    return jnp.exp(-jnp.pi**2*t)*jnp.sin(jnp.pi*x)


def whole_domain(n=101):
    """n x n points on [0, 1] x [0, T_MAX], boundaries included."""
    xx, tt = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, T_MAX, n), indexing='ij')
    return jnp.asarray(np.column_stack((xx.ravel(), tt.ravel())))


def verify():
    # u(params, X) is the analytical solution written like the network's solution
    # function. It ignores params, so None is passed for the weights below.
    u = lambda params, X: analytical(X[:,0], X[:,1])
    # The same automatic derivatives as in training (see nn_week42.d_dxk).
    ut, uxx = d_dxk(u, 1), d_dxk(d_dxk(u, 0), 0)
    X = whole_domain()
    # Largest |u_t - u_xx| over all points; should be zero up to rounding errors.
    max_residual = float(jnp.max(jnp.abs(ut(None, X) - uxx(None, X))))
    # Scale of the individual derivatives, for comparison:
    max_ut = float(jnp.max(jnp.abs(ut(None, X))))
    pts = train_points(20)
    # The cost terms of physics_model, with the analytical solution in place of the
    # network (solution=analytical); all should be zero up to rounding errors.
    pde, ic, bc = [float(v) for v in components('soft', pts, solution=analytical)(None)]
    soft = float(objective('soft', pts, LAMBDA, solution=analytical)(None))
    hard = float(objective('hard', pts, solution=analytical)(None))
    # Hard trial function, untrained network (2x30 tanh, seed 1, as in part c):
    weights = create_layers(SIZES, np.random.default_rng(SEED), 'tanh')
    xs, ts = np.linspace(0, 1, 101), np.linspace(0, T_MAX, 101)
    ic_pts = jnp.asarray(np.column_stack((xs, np.zeros_like(xs))))
    # np.vstack stacks the left-boundary and right-boundary points into one array.
    bc_pts = jnp.asarray(np.vstack((np.column_stack((np.zeros_like(ts), ts)),
                                    np.column_stack((np.ones_like(ts), ts)))))
    # Largest error of the Hard trial function at t = 0 and at x = 0 and x = 1,
    # for random (untrained) weights: should be zero, whatever the network outputs.
    hard_ic = float(jnp.max(jnp.abs(hard_u(weights, ic_pts) - jnp.sin(jnp.pi*ic_pts[:,0]))))
    hard_bc = float(jnp.max(jnp.abs(hard_u(weights, bc_pts))))
    # The network itself is far from zero at these points; the trial function cancels it.
    net_max = float(jnp.max(jnp.abs(network(weights, jnp.vstack((ic_pts, bc_pts))))))
    return dict(max_residual=max_residual, max_ut=max_ut, points=X.shape[0],
                pde=pde, ic=ic, bc=bc, soft=soft, hard=hard,
                hard_ic=hard_ic, hard_bc=hard_bc, net_max=net_max,
                ic_points=ic_pts.shape[0], bc_points=bc_pts.shape[0])


def main():
    r = verify()
    print('Analytical solution in the PINN machinery (float64)')
    # Two f-strings next to each other are joined into one string.
    print(f'  max |u_t - u_xx|, {r["points"]} points, whole domain: {r["max_residual"]:.2e}'
          f'   (max |u_t| = {r["max_ut"]:.2f})')
    print(f'  Soft cost terms, 20x20 training points: PDE {r["pde"]:.2e}  IC {r["ic"]:.2e}'
          f'  BC {r["bc"]:.2e}')
    print(f'  Soft total (lambda = {LAMBDA:g}): {r["soft"]:.2e}   Hard total: {r["hard"]:.2e}')
    print('Hard trial function, untrained network (2x30 tanh, seed 1)')
    print(f'  max |u - sin(pi x)| at t = 0, {r["ic_points"]} points: {r["hard_ic"]:.2e}')
    print(f'  max |u| at x = 0 and x = 1, {r["bc_points"]} points: {r["hard_bc"]:.2e}')
    print(f'  for comparison, max |N| at the same points: {r["net_max"]:.2f}')
    # The test passes if the largest of all the checked values is below TOLERANCE.
    worst = max(r['max_residual'], r['soft'], r['hard'], r['hard_ic'], r['hard_bc'])
    print(f'  {"PASSED" if worst < TOLERANCE else "FAILED"} (tolerance {TOLERANCE:.0e})')
    return r


# Runs main() only when the file is started directly, not when imported.
if __name__ == '__main__':
    main()
