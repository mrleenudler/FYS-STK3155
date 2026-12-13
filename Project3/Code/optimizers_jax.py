"""Full-batch Adam and Momentum using JAX lax.scan.

LLM-assisted level 4, ChatGPT GPT-6, 2026-11-15.
Adam follows UiO week42monday.ipynb; Momentum follows Project 1 convention.
Revised by Claude (Anthropic), 2026-11-22: added RMSProp (rho=0.9, as in the
course notes) and AdaGrad for the optimizer screening in optimizer_scan.py.
Adam and Momentum are unchanged.
Revised by Claude (Anthropic), 2026-11-22: optional return_path=True also returns
the weights after every step (for validation curves). The updates are unchanged.
"""
# Explanatory comments for readers new to JAX added by Claude (Anthropic),
# 2026-12-13. The code itself is unchanged.
#
# HOW THE TRAINING WORKS (overview)
# make_trainer(loss, optimizer, steps) builds and returns a function
# train(initial_weights, gamma). Calling train runs the whole gradient-descent
# loop and returns the trained weights and the cost after every step.
#
# Three JAX tools make the loop fast:
# * jax.value_and_grad(loss) gives a function that returns both the cost and
#   its gradient with respect to all weights (automatic differentiation).
# * jax.lax.scan(update, start_state, steps) is a for-loop that JAX can
#   compile: it calls update(state, step) once per step, passes the new state
#   on to the next call, and collects the second return value of every call
#   into an array (here: the cost per iteration).
# * @jax.jit compiles train once into fast machine code; the first call is
#   slow (compilation), later calls with the same shapes are fast.
#
# The weights are a list of (W, b) pairs, a so-called "pytree" (a nested
# structure of arrays). jax.tree_util.tree_map(f, a, b, ...) applies f to
# matching arrays in a, b, ... and returns a new structure of the same shape.
# That is how every update rule below is applied to every W and b at once.
import jax
import jax.numpy as jnp


def make_trainer(loss, optimizer, steps, return_path=False):
    # Stop with an error message if the optimizer name is unknown.
    if optimizer not in ('adam', 'momentum', 'rmsprop', 'adagrad'):
        raise ValueError(optimizer)
    # Short name for JAX's tools for nested structures of arrays (pytrees).
    tree = jax.tree_util

    # Decorator: train is compiled by JAX the first time it is called.
    @jax.jit
    def train(initial, gamma):
        # Zero arrays with the same shapes as the weights: the starting values of the
        # running averages m (first moment, or velocity) and v (second moment).
        zero = tree.tree_map(jnp.zeros_like, initial)
        # update(state, step) performs ONE gradient-descent step. state holds the
        # current weights, the running averages m and v, and a flag "alive" that is
        # False once the training has diverged. step counts 1, 2, 3, ...
        def update(state, step):
            weights, m, v, alive = state
            # active(st) is the normal training step, used while the run is alive.
            def active(st):
                weights, m, v, _ = st
                # cost = loss(weights), grad = its gradient: a structure like the weights, with
                # the partial derivative of the cost for every W and b.
                cost, grad = jax.value_and_grad(loss)(weights)
                # A normal Python if works here because optimizer is ordinary text that is fixed
                # before compilation (unlike "alive" below, which is an array value).
                # Momentum: velocity m <- 0.9 m + gamma * grad;  weights <- weights - m.
                # "lambda a, g: ..." is applied to every (m, grad) array pair by tree_map.
                if optimizer == 'momentum':
                    mm = tree.tree_map(lambda a, g: .9*a + gamma*g, m, grad)
                    vv = v
                    ww = tree.tree_map(lambda p, a: p-a, weights, mm)
                # RMSProp: v <- 0.9 v + 0.1 grad^2;  weights <- weights - gamma grad / sqrt(v).
                # The 1e-8 avoids division by zero.
                elif optimizer == 'rmsprop':
                    mm = m
                    vv = tree.tree_map(lambda a, g: .9*a + .1*g*g, v, grad)
                    ww = tree.tree_map(lambda p, g, b: p - gamma*g/(jnp.sqrt(b)+1e-8),
                                       weights, grad, vv)
                # AdaGrad: v <- v + grad^2 (sum of all squared gradients so far);
                # weights <- weights - gamma grad / sqrt(v).
                elif optimizer == 'adagrad':
                    mm = m
                    vv = tree.tree_map(lambda a, g: a + g*g, v, grad)
                    ww = tree.tree_map(lambda p, g, b: p - gamma*g/(jnp.sqrt(b)+1e-8),
                                       weights, grad, vv)
                # Adam (the default): m and v are running averages of the gradient and the
                # squared gradient. m / (1 - 0.9^step) and v / (1 - 0.999^step) correct for
                # both starting at zero (bias correction);
                # weights <- weights - gamma m_hat / (sqrt(v_hat) + 1e-8).
                else:
                    mm = tree.tree_map(lambda a, g: .9*a+.1*g, m, grad)
                    vv = tree.tree_map(lambda a, g: .999*a+.001*g*g, v, grad)
                    ww = tree.tree_map(lambda p,a,b:
                        p-gamma*(a/(1-.9**step))/(jnp.sqrt(b/(1-.999**step))+1e-8),
                        weights, mm, vv)
                # Divergence check: the run is still good only if the cost and every new weight
                # are finite numbers and no weight has grown to 1e8 or more.
                good = jnp.isfinite(cost)
                for p in tree.tree_leaves(ww):
                    good = good & jnp.all(jnp.isfinite(p)) & jnp.all(jnp.abs(p)<1e8)
                # jnp.where(condition, a, b) picks a if the condition holds, else b: record the
                # cost, or NaN if the run has just diverged.
                out = jnp.where(good,cost,jnp.nan)
                # Return (new state, value to record). With return_path=True the weights after
                # this step are recorded too (used for the validation curves).
                return ((ww,mm,vv,good), (out, ww) if return_path else out)
            # inactive(st): the run has already diverged. Keep the state unchanged and
            # record NaN (Python if-statements on array values are not allowed inside
            # compiled JAX code, hence this construction).
            def inactive(st):
                nan = jnp.array(jnp.nan)
                return (st, (nan, st[0]) if return_path else nan)
            # jax.lax.cond(alive, active, inactive, state) is a compiled "if": it calls
            # active(state) if alive is True, otherwise inactive(state).
            return jax.lax.cond(alive, active, inactive, state)
        # Run update for step = 1, 2, ..., steps. The start state is
        # (initial weights, m = 0, v = 0, alive = True). The final state is unpacked
        # into weights and alive (m and v are thrown away with _); outputs holds the
        # recorded value from every step.
        (weights,_,_,alive), outputs = jax.lax.scan(
            update,(initial,zero,zero,jnp.array(True)),
            jnp.arange(1,steps+1,dtype=jnp.float64))
        if return_path:
            losses, path = outputs
            return weights, losses, alive, path
        return weights, outputs, alive
    # make_trainer returns the (compiled) training function itself.
    return train
