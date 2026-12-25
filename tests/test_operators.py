import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from epsilon_estimator import estimate_epsilon, estimate_epsilon_matrix
from ehr_anssd.huber import huber_prox
from ehr_anssd.spatial_ops import temporal_diff_matrix, soft_threshold, elastic_net_grad
from ehr_anssd.admm import ehr_admm
from snr_metrics import compute_snr


class TestOperators(unittest.TestCase):
    def test_estimate_epsilon_recovers_gaussian_sigma(self):
        rng = np.random.default_rng(42)
        t = np.linspace(0, 1, 1000)
        clean = np.sin(2 * np.pi * 10 * t)
        sigma = 0.05
        est = estimate_epsilon(clean + rng.normal(0, sigma, t.shape))
        self.assertLess(abs(est - sigma), 0.01)

    def test_estimate_epsilon_matrix_ordering(self):
        rng = np.random.default_rng(0)
        U = rng.normal(0, 1, (1000, 4))
        U[:, 0] *= 0.01
        U[:, -1] *= 5.0
        eps = estimate_epsilon_matrix(U)
        self.assertEqual(eps.shape, (4,))
        self.assertLess(eps[0], eps[-1])
        self.assertTrue(np.all(eps > 0))

    def test_huber_prox_continuity_and_optimality(self):
        d = 0.3
        rho = 2.0
        boundary = d * (1.0 + 1.0 / rho)
        eps = 1e-8
        left = huber_prox(np.array([[boundary - eps]]), d, rho)[0, 0]
        right = huber_prox(np.array([[boundary + eps]]), d, rho)[0, 0]
        self.assertAlmostEqual(left, right, places=6)
        self.assertAlmostEqual(left, d, places=6)

        # Verify first-order optimality condition: H_delta'(z) + rho * (z - v) = 0
        V = np.array([[-2.0, -0.45, 0.0, 0.2, 1.5]])
        Z = huber_prox(V, np.full((1, 5), d), rho)
        grad_h = np.where(np.abs(Z) <= d, Z, d * np.sign(Z))
        residual = grad_h + rho * (Z - V)
        np.testing.assert_allclose(residual, 0.0, atol=1e-12)

    def test_soft_threshold_exactness(self):
        x = np.array([-2.0, -0.5, 0.0, 0.5, 2.0])
        np.testing.assert_allclose(soft_threshold(x, 0.5), [-1.5, 0.0, 0.0, 0.0, 1.5])

    def test_elastic_net_grad_convex_weights(self):
        X = np.random.default_rng(1).normal(size=(50, 3))
        g_clamped = elastic_net_grad(X, alpha=2.5)
        g_pure_l1 = elastic_net_grad(X, alpha=1.0, beta=0.0)
        np.testing.assert_allclose(g_clamped, g_pure_l1)

    def test_admm_converges_and_improves_snr(self):
        rng = np.random.default_rng(7)
        t = np.linspace(0, 2, 500)
        clean = np.column_stack([np.sin(2 * np.pi * 5 * t), np.cos(2 * np.pi * 8 * t)])
        noisy = clean + rng.normal(0, 0.2, clean.shape)
        # Add sparse erratic spikes
        spikes = rng.random(clean.shape) < 0.02
        noisy[spikes] += rng.choice([-1.0, 1.0], size=spikes.sum()) * 3.0

        eps = estimate_epsilon_matrix(noisy)
        denoised = ehr_admm(noisy, 1.5 * eps, alpha=0.01, beta=2.0, max_iter=200, tol=1e-4, verbose=False)
        self.assertTrue(np.all(np.isfinite(denoised)))
        self.assertEqual(denoised.shape, noisy.shape)

        D = temporal_diff_matrix(noisy.shape[0])
        self.assertEqual(D.shape, (499, 500))

        snr_in = compute_snr(clean, noisy)
        snr_out = compute_snr(clean, denoised)
        self.assertGreater(snr_out, snr_in + 5.0)

    def test_compute_snr_exact(self):
        clean = np.ones((10, 10))
        test = np.ones((10, 10)) + 0.1  # signal/noise amplitude ratio = 10 -> 20 dB
        self.assertAlmostEqual(compute_snr(clean, test), 20.0, places=10)


if __name__ == "__main__":
    unittest.main()
