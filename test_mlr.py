import unittest
import numpy as np
from scipy.stats import t
import app


class MLRTests(unittest.TestCase):
    def test_slope_tests(self):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(30, 2)) + 25
        y = 273 + X[:, 0] + rng.normal(size=30)
        design = np.column_stack((np.ones(len(y)), X))
        beta = np.linalg.lstsq(design, y, rcond=None)[0]
        variance = np.sum((y - design @ beta)**2) / 27
        se = np.sqrt(variance * np.diag(np.linalg.inv(design.T @ design)))
        expected = 2 * t.cdf(-abs(beta[1:] / se[1:]), 27)
        reg = app.LinearRegression().fit(X, y)
        np.testing.assert_allclose(app.mlr_pvalues(reg, X, y), expected)
        X = X[:, [0, 1, 1]]
        reg = app.LinearRegression().fit(X, y)
        np.testing.assert_allclose(app.mlr_pvalues(reg, X, y), [expected[0], np.nan, np.nan])

    def test_warnings_and_shares(self):
        headers = ['Split', 'A', 'A p-value', 'B', 'B p-value', 'Intercept', 'MAE']
        body = [[0, -3., .05, 1., .051, 20., 2.]]
        body.append([1, -3., .05, 1., .059, 20., 2.])
        first, second = app.mlr_summary(headers, body)
        self.assertEqual(first, ('A = 0.05', False))
        self.assertEqual(second, ('B = 0.055    the parameter B p-value exceeds 0.05', True))
        self.assertEqual(app.mlr_coefficients(headers), ['Split', 'A', 'B', 'Intercept', 'MAE'])
        self.assertEqual(app.mlr_coefficients(body[0]), [0, -3., 1., 20., 2.])
        np.testing.assert_allclose(app.coefficient_shares(body), [.75, .25])
        body[0][2] = body[1][2] = body[0][4] = np.nan
        first, second = app.mlr_summary(headers, body)
        self.assertEqual(first, ('A = N/A', False))
        self.assertIn('0.059 (1 of 2 splits)', second[0])


if __name__ == '__main__':
    unittest.main()
