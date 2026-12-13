"""Network and input differentiation from UiO week42monday.ipynb.

LLM-assisted code, level 4 (ChatGPT GPT-6, 2026-11-15). Based on
course notebook cells 3 and 26; adapted for JAX array batches.
"""
# Explanatory comments for readers new to JAX added by Claude (Anthropic),
# 2026-12-13. The code itself is unchanged.
#
# JAX in short: jax.numpy (imported as jnp) works like NumPy, but JAX can also
# (1) differentiate functions automatically and exactly (jax.grad),
# (2) compile functions to fast machine code (jax.jit), and
# (3) run a function on many inputs at once (jax.vmap).
# JAX arrays cannot be changed in place, so the code builds new arrays instead
# of assigning into old ones.
import numpy as np
import jax
import jax.numpy as jnp


# Initialization protocol, 2026-11-21:
# Xavier normal for tanh/sigmoid; He normal for ReLU/GELU/Softplus.
# Linear output: Xavier normal; biases zero.
# Source: Glorot & Bengio (2010); He et al. (2015); PyTorch nn.init
# docs. GELU and Softplus use a documented ReLU-family heuristic, not
# an independently established optimal scaling.
# INIT_ID is a label for this initialization scheme. It is stored with every
# trained model in the cache, so that a model trained with another scheme is
# never reused by mistake.
INIT_ID = 'xavier_tanh_sigmoid__he_relu_gelu_softplus__xavier_output__zero_bias_v1'
XAVIER_ACTIVATIONS = ('tanh', 'sigmoid')
HE_ACTIVATIONS = ('relu', 'gelu', 'softplus')

def create_layers(sizes, rng, activation='tanh'):
    """Normal initialization appropriate to the hidden activation.

    Hidden tanh/sigmoid: Var(W) = 2/(fan_in+fan_out).
    Hidden ReLU/GELU/Softplus: Var(W) = 2/fan_in.
    Linear output: Var(W) = 2/(fan_in+fan_out).
    All biases: 0.
    Independent RNG state passed by caller; no hidden reseeding.
    """
    if activation not in XAVIER_ACTIVATIONS + HE_ACTIVATIONS:
        raise ValueError(f'Unsupported activation {activation!r}')
    # params becomes a list with one (W, b) pair per layer.
    # zip(sizes[:-1], sizes[1:]) pairs neighbouring layer sizes: for
    # sizes = (2, 30, 30, 1) it gives (2, 30), (30, 30), (30, 1).
    # enumerate adds the layer number (index) to each pair.
    params = []
    for index, (fan_in, fan_out) in enumerate(zip(sizes[:-1], sizes[1:])):
        # output is True for the last layer (the linear output layer).
        output = index == len(sizes)-2
        # Conditional expression: Xavier variance 2/(fan_in + fan_out) for the output
        # layer and for tanh/sigmoid, otherwise He variance 2/fan_in.
        variance = (2. / (fan_in + fan_out)
                    if output or activation in XAVIER_ACTIVATIONS
                    else 2. / fan_in)
        # rng.normal(mean, standard deviation, shape) draws normal random numbers from
        # the seeded generator; jnp.asarray turns the NumPy array into a JAX array.
        W = jnp.asarray(rng.normal(0., np.sqrt(variance), (fan_in, fan_out)))
        # Biases start at zero, with the same number type (float64) as W.
        b = jnp.zeros((fan_out,), dtype=W.dtype)
        params.append((W, b))
    return params


def network(layers, X, activation='tanh'):
    """Hidden activation; output layer remains linear.

    Part d extension: LLM-assisted level 4, ChatGPT GPT-6, 2026-11-18.
    """
    # Dictionary from activation name to function. jax.nn holds ready-made
    # activation functions. "lambda x: ..." defines a small unnamed function;
    # GELU is used in its exact form (approximate=False), not the tanh approximation.
    functions = {
        'tanh': jnp.tanh,
        'sigmoid': jax.nn.sigmoid,
        'relu': jax.nn.relu,
        'gelu': lambda x: jax.nn.gelu(x, approximate=False),
        'softplus': jax.nn.softplus,
    }
    if activation not in functions:
        raise ValueError(f'Unknown activation: {activation}')
    # act is now the chosen activation function itself (in Python, functions are
    # values that can be stored in variables and passed around).
    act = functions[activation]
    # X has one row per point (x, t) and two columns. The loop sends all rows
    # through the network at once.
    values = X
    for index, (W, b) in enumerate(layers):
        # @ is matrix multiplication: z = values W + b, for every row at once.
        z = values @ W + b
        # Activation on every hidden layer, none on the last layer (linear output).
        values = act(z) if index < len(layers)-1 else z
    # The output has shape (number of points, 1); [:, 0] makes it a flat array with
    # one value N(x, t) per point.
    return values[:, 0]


# d_dxk(fun, k) returns a NEW function that computes the partial derivative of
# fun with respect to input column k (k = 0: x, k = 1: t) at every point.
# u_t is d_dxk(u, 1), and u_xx is the derivative applied twice: d_dxk(d_dxk(u, 0), 0).
def d_dxk(fun, k):
    """Input partial derivative, with automatic differentiation and batching."""
    def partial(layers, X):
        # scalar(xk, row) gives the output for ONE point as a single number, seen as a
        # function of the one coordinate xk. row.at[k].set(xk) means "a copy of row with
        # element k replaced by xk" (JAX arrays cannot be changed in place).
        # [None, :] turns the row into a one-row matrix, because fun expects a matrix of
        # points; [0] takes the single output value out again.
        def scalar(xk, row):
            return fun(layers, row.at[k].set(xk)[None, :])[0]
        # jax.grad(scalar) is a new function: the derivative of scalar with respect to
        # its first argument xk, computed exactly by automatic differentiation (not by
        # finite differences). jax.vmap(...) runs it for every point at once: it pairs
        # element i of X[:, k] with row i of X and returns one derivative per point.
        return jax.vmap(jax.grad(scalar))(X[:, k], X)
    # Return the inner function. It remembers fun and k (a "closure").
    return partial
