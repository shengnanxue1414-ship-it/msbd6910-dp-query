import unittest
import numpy as np
from src.mechanisms import Contributions, sample_r2t, thresholds, truncate_lp, check_domain


class MechanismTests(unittest.TestCase):
    def test_shared_customer_and_supplier_constraints(self):
        # c1-s1:8, c1-s2:7, c2-s1:6. At tau=10 the optimum is 16:
        # x=3,y=7,z=6. Upper bound: x+y <= 10 and z <= 6.
        data = Contributions([1, 1, 2], [1, 2, 1], [8, 7, 6])
        for tau, expected in [(0, 0), (5, 10), (10, 16), (16, 21)]:
            self.assertAlmostEqual(truncate_lp(data, tau)[0], expected)

    def test_add_remove_one_entity_sensitivity(self):
        data = Contributions([1, 1, 2], [1, 2, 1], [8, 7, 6])
        for tau in [1, 4, 10]:
            full = truncate_lp(data, tau)[0]
            for ids in [data.customers, data.suppliers]:
                for entity in np.unique(ids):
                    keep = ids != entity
                    neighbor = Contributions(data.customers[keep], data.suppliers[keep], data.weights[keep])
                    difference = full - truncate_lp(neighbor, tau)[0]
                    self.assertGreaterEqual(difference, -1e-7)
                    self.assertLessEqual(difference, tau + 1e-7)

    def test_lp_against_exhaustive_integer_reference(self):
        # This bipartite flow LP has an integral optimum for integer inputs.
        from itertools import product
        weights = [3, 2, 4, 1]
        data = Contributions([1, 1, 2, 2], [1, 2, 1, 2], weights)
        for tau in [1, 2, 3, 5]:
            reference = max(sum(x) for x in product(*[range(w+1) for w in weights])
                            if max(x[0]+x[1], x[2]+x[3], x[0]+x[2], x[1]+x[3]) <= tau)
            self.assertAlmostEqual(truncate_lp(data, tau)[0], reference)

    def test_single_entity_closed_form(self):
        data = Contributions([1, 1, 2], [3, 4, 5], [8, 7, 6])
        self.assertAlmostEqual(truncate_lp(data, 10)[0], 16)

    def test_partial_entity_record_deletion_sensitivity(self):
        # Paper adjacency permits subsets of a root's records, not only whole roots.
        from itertools import combinations
        data = Contributions([1, 1, 2, 2], [1, 2, 1, 2], [3, 2, 4, 1])
        for tau in [1, 3, 6]:
            original = truncate_lp(data, tau)[0]
            for ids in [data.customers, data.suppliers]:
                for entity in np.unique(ids):
                    indices = np.flatnonzero(ids == entity)
                    for n in range(1, len(indices) + 1):
                        for removed in combinations(indices, n):
                            keep = np.ones(len(data.weights), dtype=bool)
                            keep[list(removed)] = False
                            neighbor = Contributions(data.customers[keep], data.suppliers[keep], data.weights[keep])
                            change = original - truncate_lp(neighbor, tau)[0]
                            self.assertGreaterEqual(change, -1e-7)
                            self.assertLessEqual(change, tau + 1e-7)

    def test_empty_and_invalid_inputs(self):
        self.assertEqual(truncate_lp(Contributions([], [], []), 4)[0], 0)
        for bad in [-1, float("nan")]:
            with self.assertRaises(ValueError):
                Contributions([1], [1], [bad])
        with self.assertRaises(ValueError):
            thresholds(100)
        with self.assertRaises(ValueError):
            check_domain(Contributions([1], [1], [20]), 16)

    def test_r2t_budget_and_noise_scale_with_recording_rng(self):
        class ZeroNoise:
            def laplace(self, loc, scale, size):
                np.testing.assert_allclose(scale, [2, 4, 8])  # m*tau/epsilon
                self.size = size
                return np.zeros(size)
        rng = ZeroNoise()
        result = sample_r2t([100, 100, 100], thresholds(8), 3, .1, rng, 2)
        np.testing.assert_allclose(result, [100 - 2*np.log(30)] * 2)
        self.assertEqual(rng.size, (2, 3))


if __name__ == "__main__":
    unittest.main()
