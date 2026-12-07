import random
import unittest
import numpy as np
from fleets.dispatch import algorithms as alg

class AssignmentAlgorithmTests(unittest.TestCase):

    def setUp(self):
        self.C = np.array([
            [1.0, np.inf, 8.0, np.inf],
            [1.2, 2.0, np.inf, np.inf],
            [np.inf, 1.5, 1.0, 5.0],
            [np.inf, np.inf, 2.0, 1.0],
        ])
        alg.reset_round_robin_state()

    def test_eight_algorithms_registered(self):
        self.assertEqual(len(alg.ALGORITHMS), 8)

    def test_maximum_feasible_matching(self):
        self.assertEqual(
            alg.maximum_feasible_matching_size(self.C), 4
        )

    def test_all_algorithms_return_valid_pairs(self):
        for name, fn in alg.ALGORITHMS.items():
            with self.subTest(algorithm=name):
                kwargs = {}

                if name in {"random", "annealing"}:
                    kwargs["rng"] = random.Random(1234)

                if name == "roundrobin":
                    kwargs["vehicle_ids"] = [10, 20, 30, 40]

                pairs = fn(self.C.copy(), **kwargs)

                self.assertEqual(
                    alg.validate_assignment_pairs(self.C, pairs),
                    len(pairs)
                )
                self.assertLessEqual(len(pairs), 4)

    def test_seeded_random_is_repeatable(self):
        a = alg.assign_random(
            self.C.copy(), rng=random.Random(91)
        )
        b = alg.assign_random(
            self.C.copy(), rng=random.Random(91)
        )
        self.assertEqual(a, b)

    def test_seeded_annealing_is_repeatable(self):
        a = alg.assign_simulated_annealing(
            self.C.copy(), rng=random.Random(91)
        )
        b = alg.assign_simulated_annealing(
            self.C.copy(), rng=random.Random(91)
        )
        self.assertEqual(a, b)

if __name__ == "__main__":
    unittest.main()
