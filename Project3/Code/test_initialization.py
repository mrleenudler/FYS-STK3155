"""Tests of the initialization protocol and cached model identity.

LLM-assisted level 4, ChatGPT GPT-6, November 2026.
Revised by Claude (Anthropic), 2026-11-29: caches must also carry the current
collocation layout (POINTS_ID); the GELU 2x30 check and the CSV row count cover
every seed.
"""
# Explanatory comments for beginners added by Claude (Anthropic), 2026-12-13.
# The code itself is unchanged.
#
# unittest: every method whose name starts with test_ in a class derived from
# unittest.TestCase is run as a test. np.testing.assert_... and
# self.assert... stop the test with an error message if the check fails.
import unittest
import json
from pathlib import Path
import numpy as np
import jax.numpy as jnp
from nn_week42 import create_layers, INIT_ID
from physics_model import SIZES, SEEDS, POINTS_ID, train_points, hard_u

class TestInit(unittest.TestCase):
    def test_shapes_biases_and_seed(self):
        # Same seed must give exactly the same weights, and all biases must be zero.
        for activation in ('tanh','sigmoid','relu','gelu','softplus'):
            a=create_layers(SIZES,np.random.default_rng(42),activation)
            b=create_layers(SIZES,np.random.default_rng(42),activation)
            for (wa,ba),(wb,bb) in zip(a,b):
                np.testing.assert_array_equal(wa,wb)
                np.testing.assert_array_equal(ba,bb)
                self.assertTrue(np.all(np.asarray(ba)==0))
    def test_activation_group_scales(self):
        tanh=create_layers(SIZES,np.random.default_rng(1),'tanh')
        sigmoid=create_layers(SIZES,np.random.default_rng(1),'sigmoid')
        relu=create_layers(SIZES,np.random.default_rng(1),'relu')
        gelu=create_layers(SIZES,np.random.default_rng(1),'gelu')
        softplus=create_layers(SIZES,np.random.default_rng(1),'softplus')
        for (a,_),(b,_) in zip(tanh,sigmoid):
            np.testing.assert_array_equal(a,b)
        for (a,_),(b,_),(c,_) in zip(relu,gelu,softplus):
            np.testing.assert_array_equal(a,b)
            np.testing.assert_array_equal(a,c)
        # Verify that our scale relative to Xavier is exact on the first layer.
        # He variance 2/fan_in against Xavier 2/(fan_in + fan_out) for the first layer
        # (fan_in = 2, fan_out = 30): the ratio of the standard deviations.
        factor=np.sqrt((2/2)/(2/(2+30)))
        np.testing.assert_allclose(np.asarray(relu[0][0]), np.asarray(tanh[0][0])*factor,rtol=1e-13,atol=1e-13)
        # Output layer identical across all activations for the same shape / seed.
        np.testing.assert_array_equal(tanh[-1][0],relu[-1][0])
    def test_hard_initial_condition(self):
        # The Hard trial function must equal sin(pi x) at t = 0 for any weights.
        # pts=train_points(20)[1] picks the initial-condition points.
        weights=create_layers(SIZES,np.random.default_rng(1),'relu')
        pts=train_points(20)[1]
        np.testing.assert_allclose(hard_u(weights,pts,'relu'),np.sin(np.pi*np.asarray(pts[:,0])),atol=1e-13)
    def test_no_legacy_initialization_caches(self):
        # Every cached model must have been trained with the current initialization
        # and collocation layout. glob('*.npz') lists all .npz files in the folder.
        root=Path(__file__).resolve().parent
        for dirn in ('long','activations','architectures','scan','lambda'):
            for path in (root/'cache'/dirn).glob('*.npz'):
                with np.load(path,allow_pickle=False) as f:
                    key='settings' if 'settings' in f else 'record'
                    rec=json.loads(str(f[key]))
                    self.assertEqual(rec.get('init',rec.get('initialization')), INIT_ID, path.name)
                    self.assertEqual(rec.get('points'), POINTS_ID, path.name)

    def test_gelu_2x30_identical_across_studies(self):
        """The 2x30 runs of the architecture study equal the matching earlier runs.

        Revised by Claude (Anthropic), 2026-11-30: hard uses tanh in the architecture
        study, so hard 2x30 is compared with the hard long run (tanh, Momentum 0.01);
        soft 2x30 is compared with the GELU run of the activation study.
        """
        import csv
        root=Path(__file__).resolve().parent
        activation={'hard':'tanh','soft':'gelu'}
        # csv.DictReader reads each CSV row as a dictionary (column name -> value).
        with (root/'results'/'d_activation_rmse.csv').open(newline='') as f:
            acts=list(csv.DictReader(f))
        with (root/'results'/'e_architecture_rmse.csv').open(newline='') as f:
            arch=list(csv.DictReader(f))
        for mode in ('hard','soft'):
            for seed in SEEDS:
                # next(r for r in ... if ...) gives the first row that matches.
                d=next(r for r in acts if r['method']==mode and r['activation']==activation[mode]
                       and int(r['seed'])==seed)
                e=next(r for r in arch if r['method']==mode and r['architecture']=='2x30'
                       and int(r['seed'])==seed)
                # Same weights (checked below); the RMSE is computed by two code paths
                # (jit and no jit), so it may differ in the last digit.
                np.testing.assert_allclose(float(d['rmse_domain_11x101']),
                                           float(e['rmse_domain_11x101']),rtol=1e-12)
                earlier=(root/'cache'/'long'/f'hard_momentum_0.01_seed{seed}.npz' if mode=='hard'
                         else root/'cache'/'activations'/f'soft_gelu_seed{seed}.npz')
                with np.load(earlier,allow_pickle=False) as a, \
                     np.load(root/'cache'/'architectures'/f'{mode}_2x30_{activation[mode]}_seed{seed}.npz',allow_pickle=False) as b:
                    for i in range(6):
                        # The long run also records the weight path, which may change
                        # the compiled program slightly; allow rounding differences.
                        np.testing.assert_allclose(a[f'param_{i}'],b[f'param_{i}'],rtol=1e-9,atol=1e-12)

    def test_hard_t_zero_exact_in_max_error_csv(self):
        import csv
        root=Path(__file__).resolve().parent
        with (root/'results'/'d_activation_max_error_over_time.csv').open(newline='') as f:
            rows=list(csv.DictReader(f))
        # 10 rows per seed: 5 activations x 2 methods.
        self.assertEqual(len(rows),10*len(SEEDS))
        for row in rows:
            if row['method']=='hard':
                self.assertEqual(float(row['t_0']),0.)

# Runs the tests when the file is started directly.
if __name__=='__main__':unittest.main()
