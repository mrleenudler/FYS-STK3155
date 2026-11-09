"""
Tests of the neural network in nn.py.

Run with
    python tests.py
Each test prints PASS and the largest deviation it found, or raises an
AssertionError with an explanation. The output is also saved in
results/tests.txt.

LLM-assisted
------------
Tool: Claude (Opus 5.5 and Sonnet 5.5, claude.ai, October-November 2026)
Role: Wrote the file (level 4). The two checks are the ones the project text
asks for (learning goal 10): the backpropagation gradient against automatic
differentiation, and a linear network against the closed-form OLS solution.
"""

from pathlib import Path

import numpy as np

from common import design_matrix, ols_fit, split_data, Scaler
from nn import NeuralNetwork, one_hot, train


def test_gradient_against_jax() -> str:
    """
    Backpropagation agrees with jax.grad for every hidden activation, for MSE
    with linear output, cross entropy with softmax output and binary cross
    entropy with sigmoid output, with and without L1/L2 penalty.

    LLM-assisted: Claude, see module docstring.
    """
    rng = np.random.default_rng(3)
    X = rng.normal(size=(25, 4))
    y_reg = rng.normal(size=(25, 2))
    y_cls = one_hot(rng.integers(0, 3, 25), 3)
    y_bin = rng.integers(0, 2, (25, 1)).astype(float)
    largest = 0.0                      # largest |own - JAX| over all combinations, layers, weights and biases
    for hidden in ["sigmoid", "relu", "leaky_relu"]:
        for cost, out, y in [("mse", "linear", y_reg), ("cross_entropy", "softmax", y_cls),
                             ("binary_cross_entropy", "sigmoid", y_bin)]:
            for penalty in [None, "l2", "l1"]:
                net = NeuralNetwork(4, [6, 5, y.shape[1]], [hidden, hidden, out], cost, seed=7)
                own = net.compute_gradient(X, y, lam=0.1, penalty=penalty)
                ref = net.jax_gradient(X, y, lam=0.1, penalty=penalty)
                for l, ((dW, db), (dW_j, db_j)) in enumerate(zip(own, ref)):
                    largest = max(largest, np.max(np.abs(dW - dW_j)), np.max(np.abs(db - db_j)))
                    assert np.allclose(dW, dW_j, atol=1e-12) and np.allclose(db, db_j, atol=1e-12), \
                        f"Gradient differs from JAX: {hidden}, {cost}, penalty={penalty}, layer {l}"
    return (f"27 combinations (3 hidden activations x 3 cost functions x no/L2/L1 penalty): "
            f"largest |backpropagation - jax.grad| = {largest:.1e}")


def test_linear_network_is_ols() -> str:
    """
    A network with no hidden layer and a linear output is z = X W + b, which
    is the OLS model with an intercept. Trained on the standardised design
    matrix of Project 1 (degree 5, seed 42), plain gradient descent must reach
    the closed-form OLS parameters, and the bias must be the mean of y.

    LLM-assisted: Claude, see module docstring.
    """
    x_train, _, y_train, _ = split_data(100, 0.1, seed=42)
    X = design_matrix(x_train, 5)
    scaler = Scaler().fit(X, y_train)
    X_s = scaler.transform_X(X)
    theta_ols = ols_fit(X_s, scaler.transform_y(y_train))

    # Learning rate from the largest eigenvalue of the Hessian (2/n) A^T A of the
    # cost in (W, b), A = [X_s, 1]; plain GD converges for gamma < 2 / mu_max.
    A = np.column_stack([X_s, np.ones(len(X_s))])
    mu_max = np.linalg.eigvalsh(2.0 / len(A) * A.T @ A).max()

    net = NeuralNetwork(X_s.shape[1], [1], ["linear"], "mse", seed=0)
    train(net, X_s, y_train.reshape(-1, 1), method="plain", gamma=0.99 / mu_max, n_epochs=20000)
    W, b = net.layers[0]
    assert np.max(np.abs(W.ravel() - theta_ols)) < 1e-6, \
        f"Linear network does not reproduce OLS: max |W - theta| = {np.max(np.abs(W.ravel() - theta_ols)):.1e}"
    assert abs(b[0] - y_train.mean()) < 1e-6, "Bias is not the mean of y"
    return (f"largest |W - theta_OLS| = {np.max(np.abs(W.ravel() - theta_ols)):.1e}, "
            f"|b - mean(y)| = {abs(b[0] - y_train.mean()):.1e}")


if __name__ == "__main__":
    lines = []
    for test in [test_gradient_against_jax, test_linear_network_is_ols]:
        detail = test()
        lines += [f"PASS {test.__name__}", f"     {detail}"]
        print(lines[-2]); print(lines[-1])
    (Path(__file__).resolve().parent / "results" / "tests.txt").write_text("\n".join(lines) + "\n")
