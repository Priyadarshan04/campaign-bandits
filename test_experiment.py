import unittest

import numpy as np

from experiment import ACTIONS, N, Thompson, population, simulate


class ExperimentTests(unittest.TestCase):
    def test_action_space(self):
        self.assertEqual(len(set(ACTIONS)), 36)
        self.assertEqual(N, 36)

    def test_offset_preserves_ranks_and_ties(self):
        x, base, scores = population(500, np.random.default_rng(4))
        expected = 2 * (x[:, -2] - x[:, -1])
        np.testing.assert_allclose(scores - base, np.repeat(expected[:, None], N, axis=1))
        np.testing.assert_array_equal(np.argsort(base, kind="stable"),
                                      np.argsort(scores, kind="stable"))

    def test_optimum_matches_preferences(self):
        x, _, scores = population(100, np.random.default_rng(2))
        # T1 occupies the first twelve actions, grouped by channel then time.
        expected = 4 * x[:, 1:4].argmax(axis=1) + x[:, 4:8].argmax(axis=1)
        np.testing.assert_array_equal(scores.argmax(axis=1), expected)

    def test_online_update_matches_batch_solution(self):
        model = Thompson(2, np.random.default_rng(1))
        x = np.array([[1., 0.], [1., 1.], [1., -1.]])
        y = np.array([1., 2., 0.])
        for row, value in zip(x, y):
            model.observe(3, row, value)
        gram = x.T @ x + 0.25**2 * np.eye(2)
        np.testing.assert_allclose(model.mean[3], np.linalg.solve(gram, x.T @ y))
        np.testing.assert_allclose(model.inv_gram[3], np.linalg.inv(gram), atol=1e-12)
        np.testing.assert_array_equal(model.mean[0], np.zeros(2))

    def test_replay(self):
        a, unchanged = simulate(7, 200)
        b, _ = simulate(7, 200)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(unchanged, 200)
        self.assertTrue(np.all(a >= 0))


if __name__ == "__main__":
    unittest.main()
