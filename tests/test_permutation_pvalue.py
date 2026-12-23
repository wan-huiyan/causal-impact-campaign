"""Run: python3 -m unittest discover -s tests -p 'test_*.py'"""
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugins/causal-impact-campaign/scripts"))

from permutation_pvalue import compute_permutation_pvalue  # noqa: E402

N_RUNS = 4000
N_SHUFFLES = 99  # 99 shuffles lets p <= 0.05 happen exactly 5% of the time
WINDOW_DAYS = 14


def no_effect_window(rng):
    """Summed effect of a window in which nothing happened."""
    return sum(rng.gauss(0, 1) for _ in range(WINDOW_DAYS))


def pass_rate(seed, sign=None):
    """Share of no-effect runs with p <= 0.05. `sign` keeps only runs whose real effect has that sign."""
    rng = random.Random(seed)
    hits = runs = 0
    while runs < N_RUNS:
        real = no_effect_window(rng)
        if sign and real * sign < 0:
            continue
        nulls = [no_effect_window(rng) for _ in range(N_SHUFFLES)]
        hits += compute_permutation_pvalue(real, nulls) <= 0.05
        runs += 1
    return hits / N_RUNS


class PermutationPValue(unittest.TestCase):
    def test_no_effect_data_passes_a_5_percent_test_about_5_percent_of_the_time(self):
        rate = pass_rate(seed=1)
        self.assertGreater(rate, 0.04, f"pass rate {rate:.3f}")
        self.assertLess(rate, 0.06, f"pass rate {rate:.3f}")

    def test_negative_effects_are_treated_like_positive_ones(self):
        rate = pass_rate(seed=2, sign=-1)
        self.assertGreater(rate, 0.04, f"pass rate {rate:.3f}")
        self.assertLess(rate, 0.06, f"pass rate {rate:.3f}")

    def test_counts_both_tails(self):
        self.assertEqual(compute_permutation_pvalue(2.0, [-3.0, 3.0, 1.0, -1.0]), 3 / 5)
        self.assertEqual(compute_permutation_pvalue(-2.0, [-3.0, 3.0, 1.0, -1.0]), 3 / 5)

    def test_failed_shuffles_are_left_out(self):
        self.assertEqual(compute_permutation_pvalue(2.0, [None, float("nan"), 1.0]), 1 / 2)

    def test_a_failed_real_fit_is_not_reported_as_significant(self):
        for missing in (None, float("nan")):
            with self.assertRaises(ValueError):
                compute_permutation_pvalue(missing, [1.0, 2.0, 3.0])


if __name__ == "__main__":
    unittest.main()
