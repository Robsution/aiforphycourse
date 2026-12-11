import unittest

import numpy as np

from symbolic import fit, predict, relative_rmse
from wavefunctions import psi_2s, psi_2p, psi_3d, sample_points


class SymbolicRegressionTests(unittest.TestCase):
    def check_fit(self, wavefunction, expected_terms: tuple[int, ...],
                  expected_decay: float) -> None:
        """Compare the chosen terms, rate, and predictions on fresh points."""
        r, z = sample_points(400, seed=42)
        rv, zv = sample_points(200, seed=43)
        rt, zt = sample_points(1000, seed=44)
        model = fit(r, z, wavefunction(r, z), rv, zv, wavefunction(rv, zv))
        terms, _, decay = model
        self.assertEqual(terms, expected_terms)
        self.assertAlmostEqual(decay, expected_decay, places=7)
        self.assertLess(relative_rmse(wavefunction(rt, zt), predict(rt, zt, *model)), 1e-7)

    def test_hydrogen(self) -> None:
        """Check the three homework fits."""
        self.check_fit(psi_2s, (0, 1), 0.5)
        self.check_fit(psi_2p, (2,), 0.5)
        self.check_fit(psi_3d, (3, 5), 1 / 3)

    def test_different_expression(self) -> None:
        """Check that the search can select a term unused by the orbitals."""
        def wavefunction(r, z):
            return (0.8 - 0.2 * r * z) * np.exp(-0.731 * r)

        self.check_fit(wavefunction, (0, 4), 0.731)

    def test_zero_reference(self) -> None:
        """An all-zero reference has no relative error scale."""
        with self.assertRaises(ValueError):
            relative_rmse(np.zeros(3), np.zeros(3))


if __name__ == "__main__":
    unittest.main()
