"""Small reproducibility checks; LLM-assisted level 4, GPT-6, 2026-11-15.

Revised by Claude (Anthropic), 2026-11-29: PDE points on the whole 20x20 grid;
long runs and activation results checked for every seed.
"""
# Explanatory comments for beginners added by Claude (Anthropic), 2026-12-13.
# The code itself is unchanged.
#
# unittest: every method whose name starts with test_ in a class derived from
# unittest.TestCase is run as a test. np.testing.assert_... and
# self.assert... stop the test with an error message if the check fails.
import csv
import unittest
from pathlib import Path
import jax
# Use 64-bit floating point numbers in JAX (JAX uses 32-bit by default).
jax.config.update('jax_enable_x64',True)
import numpy as np
from nn_week42 import create_layers,d_dxk
from physics_model import SIZES,SEEDS,hard_u,train_points,validation_points
from long_runs import load

ROOT=Path(__file__).resolve().parent


class PartCTests(unittest.TestCase):
    def test_hard_constraints(self):
        # The Hard trial function must meet the initial and boundary conditions for any
        # (here untrained) weights, and the 20x20 grid must give 400 PDE points.
        theta=create_layers(SIZES,np.random.default_rng(1))
        pde,ic,left,right=train_points(20)
        np.testing.assert_allclose(hard_u(theta,ic),np.sin(np.pi*np.asarray(ic[:,0])),atol=1e-13)
        np.testing.assert_allclose(hard_u(theta,left),0.,atol=1e-13)
        np.testing.assert_allclose(hard_u(theta,right),0.,atol=1e-13)
        self.assertEqual(pde.shape,(400,2))

    def test_different_validation_grid(self):
        pde,ic,left,right=validation_points(41)
        self.assertEqual(pde.shape,(1681,2))
        self.assertEqual(ic.shape,(41,2))
        self.assertEqual(left.shape,(41,2))
        self.assertEqual(right.shape,(41,2))
        # No validation point may coincide with a training point: for every training
        # point p, np.isclose compares it with all validation points, and
        # np.all(..., axis=1) is True where both x and t match.
        training=np.asarray(train_points(20)[0])
        validation=np.asarray(pde)
        self.assertFalse(any(np.all(np.isclose(validation,p),axis=1).any() for p in training))

    def test_long_cached_models(self):
        # Every long run (5 configurations x 5 seeds) must be in the cache and have
        # 5000 iterations; result[1] is the cost trace, [-1, 0] its last iteration number.
        for mode,opt,rate in [('hard','momentum',.01),('hard','adam',.003),('hard','adagrad',.3),
                              ('soft','adam',.001),('soft','momentum',.003)]:
            for seed in SEEDS:
                result=load(mode,opt,rate,seed=seed)
                self.assertIsNotNone(result,f'{mode} {opt} {rate} seed {seed}')
                self.assertEqual(result[1][-1,0],5000)

    def test_scan_and_figures(self):
        with (ROOT/'results'/'c_scan_history.csv').open(newline='') as fp:
            rows=list(csv.DictReader(fp))
        # A set comprehension: the distinct (method, grid, rate) combinations.
        keys={(r['mode'],r['grid'],r['learning_rate']) for r in rows}
        self.assertEqual(len(keys),24)
        self.assertEqual(len(rows),24*61)  # 1,20,...,1200
        # Revised by Claude (Anthropic), 2026-11-22: check that the required figures exist, not that
        # no other figures exist (part b writes to the same folder).
        # The names of all PDF files in the figures folder. assertLessEqual on two sets
        # checks that every required figure is among them.
        names={p.name for p in (ROOT/'figures').glob('*.pdf')}
        self.assertLessEqual({'c_scan_convergence.pdf',
                                'c_long_convergence_20x20.pdf',
                                'c_analytic_absolute_errors_t1_t2.pdf',
                                'd_activation_absolute_errors_t1_t2.pdf',
                                'd_relu_profiles_t1_t2.pdf',
                                'd_activation_max_error_over_time_log.pdf',
                                'b_profiles.pdf','b_absolute_error.pdf',
                                'b_max_error_by_dx.pdf',
                                'c_optimizer_scan.pdf'},names)

    def test_part_d_activation_outputs(self):
        from nn_week42 import network
        import jax.numpy as jnp
        from part_c import ACTIVATIONS, ACTIVATION_CONFIGS
        weights=create_layers(SIZES,np.random.default_rng(1))
        # One point (x, t) = (0.25, 0.10) as a one-row matrix.
        x=jnp.array([[0.25,0.10]])
        for activation in ACTIVATIONS:
            y=float(network(weights,x,activation)[0])
            self.assertTrue(np.isfinite(y),activation)
        with (ROOT/'results'/'d_activation_rmse.csv').open(newline='') as f:
            data=list(csv.DictReader(f))
        self.assertEqual(len(data),10*len(SEEDS))
        # Every combination of method and activation must be present.
        self.assertEqual({(r['method'],r['activation']) for r in data},
                         {(m,a) for m,_,_ in ACTIVATION_CONFIGS for a in ACTIVATIONS})


    def test_relu_predictions_use_relu(self):
        """Guard against accidentally evaluating ReLU-trained weights with tanh."""
        import jax.numpy as jnp
        from part_c import activation_weights, predictions
        from physics_model import soft_u
        # ReLU-trained weights must be evaluated with ReLU (not tanh) in part_c.
        weights = activation_weights('soft', 'relu', 'adam', 0.001)
        xx = np.array([0.25, 0.5, 0.75])
        tt = np.array([0.2, 0.2, 0.2])
        expected = np.asarray(soft_u(weights, jnp.asarray(np.column_stack((xx,tt))), 'relu'))
        np.testing.assert_allclose(predictions(weights, 'soft', xx, tt, 'relu'),
                                   expected, rtol=1e-12, atol=1e-12)


    def test_analytical_solution_verification(self):
        """Revised by Claude (Anthropic), 2026-11-26: see verify_pinn.py."""
        from verify_pinn import verify, TOLERANCE
        r=verify()
        # The verification of verify_pinn.py: every value must be below TOLERANCE.
        for key in ('max_residual','pde','ic','bc','soft','hard','hard_ic','hard_bc'):
            self.assertLess(r[key],TOLERANCE,key)


# Runs the tests when the file is started directly.
if __name__=='__main__': unittest.main()
