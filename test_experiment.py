"""Sanity checks. Run with: python -m unittest -v"""
import unittest

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

from experiment import *


class Checks(unittest.TestCase):
    def test_values_add_up_to_the_prediction(self):
        model, Xtr, Xte = fit()
        row = Xte.iloc[0].values
        phi, base = shapley(model.predict, row, Xtr.values, n_orders=50)
        self.assertAlmostEqual(base + phi.sum(), model.predict([row])[0], places=6)

    def test_linear_model_matches_closed_form(self):
        w = np.array([2.0, -1.0, 0.0])
        bg = np.zeros((5, 3))
        phi, _ = shapley(lambda X: X @ w, np.array([1.0, 1.0, 1.0]), bg, n_orders=5)
        np.testing.assert_allclose(phi, w)

    def test_run_gives_a_finite_table(self):
        table, _ = run()
        self.assertGreater(len(table), 0)
        numbers = table.select_dtypes("number").to_numpy(dtype=float)
        self.assertTrue(np.isfinite(numbers).all())


if __name__ == "__main__":
    unittest.main()
