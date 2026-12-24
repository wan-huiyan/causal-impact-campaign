"""proof/planted-lift: the traps are really in the data, the skill's printed checks act on them,
and the committed summary matches the committed rows. No model package needed."""
import importlib.util
import unittest
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
except ImportError:
    pd = None

PROOF = Path(__file__).resolve().parents[1] / "proof/planted-lift"


@unittest.skipIf(pd is None, "pandas is not installed")
class PlantedLift(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("planted_lift", PROOF / "run.py")
        cls.proof = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.proof)

    def test_the_planted_lift_and_paid_jump_are_in_the_data(self):
        flat = self.proof.synthetic_sales(2, 0.0, 0.0)
        lifted = self.proof.synthetic_sales(2, 0.10, 0.25)
        during = flat.date >= self.proof.CAMPAIGN_START
        self.assertTrue((lifted.revenue[~during] == flat.revenue[~during]).all())
        self.assertAlmostEqual(lifted.revenue[during].sum() / flat.revenue[during].sum(), 1.10, places=3)
        self.assertAlmostEqual(lifted.paid_sessions[during].sum() / flat.paid_sessions[during].sum(), 1.25,
                               places=2)

    def test_the_added_cases_differ_from_the_main_one_as_they_say(self):
        flat, other = (self.proof.synthetic_sales(2, 0.0, jump, extra_paid_sells=True) for jump in (0.0, 0.25))
        during = flat.date >= self.proof.CAMPAIGN_START
        extra = other.paid_sessions[during] - flat.paid_sessions[during]
        self.assertAlmostEqual((other.revenue[during] - flat.revenue[during]).sum() / extra.sum(), 5, places=1)
        noise = {}
        for carry in (0.0, 0.8):
            df = self.proof.synthetic_sales(2, 0.0, 0.0, carry_over=carry)
            noise[carry] = df.revenue - 5 * (df.organic_sessions + df.paid_sessions)
        self.assertLess(abs(noise[0.0].autocorr()), 0.15)
        self.assertGreater(noise[0.8].autocorr(), 0.7)
        self.assertLess(abs(noise[0.8].std() / noise[0.0].std() - 1), 0.25)
        df = self.proof.synthetic_sales(2, 0.10, 0.25)
        zeroed = self.proof.zero_filled(df, zero_sessions=True)
        masked = zeroed.index.month.isin(self.proof.MASKED_MONTHS) & (zeroed.index < self.proof.CAMPAIGN_START)
        self.assertTrue((zeroed.loc[masked, ["revenue", *self.proof.COVARIATES]] == 0).all().all())
        self.assertTrue((self.proof.zero_filled(df).loc[masked, self.proof.COVARIATES] > 0).all().all())

    def test_the_printed_checks_stop_the_zero_filled_table_and_show_the_moved_covariate(self):
        df = self.proof.synthetic_sales(2, 0.10, 0.25)
        self.assertTrue(self.proof.mask_check_stops(df))
        moved = self.proof.moved_covariates(self.proof.run_checks(self.proof.apply_mask(df)))
        self.assertGreaterEqual(moved["paid_sessions"], 0.10)
        self.assertLess(abs(moved["organic_sessions"]), 0.10)

    def test_the_covariate_rule_drops_only_what_raises_the_effect(self):
        effects = {("organic_sessions", "paid_sessions"): 0.02, ("organic_sessions",): 0.10,
                   ("paid_sessions",): 0.021}
        estimate = lambda _data, covariates: effects[tuple(covariates)]
        kept, with_all, final = self.proof.apply_covariate_rule(
            None, {"organic_sessions": 0.12, "paid_sessions": 0.25}, estimate)
        self.assertEqual((kept, with_all, final), (["organic_sessions"], 0.02, 0.10))
        kept, _, final = self.proof.apply_covariate_rule(
            None, {"organic_sessions": 0.02, "paid_sessions": 0.09}, estimate)
        self.assertEqual((kept, final), (["organic_sessions", "paid_sessions"], 0.02))

    def test_the_committed_reports_match_the_committed_rows(self):
        for model, rows_file, output, versions in (("regression", "results.csv", "output.txt", None),
                                                   ("bsts", "results-bsts.csv", "output-bsts.txt",
                                                    "versions-bsts.txt")):
            with self.subTest(model=model):
                rows = self.proof.read_rows(PROOF / rows_file)
                per_row = {name: 200 if model == "regression" else spec[3]
                           for name, spec in self.proof.SCENARIOS.items()}
                self.assertEqual(len(rows), sum(per_row.values()))
                text = (PROOF / output).read_text()
                header = (PROOF / versions).read_text() if versions else text.split("\n")[3] + "\n"
                self.assertEqual(text, self.proof.summarise(rows, model, header))

    def test_the_committed_regression_rows_are_what_the_script_gives(self):
        rows = {(r["scenario"], int(r["seed"])): r for r in self.proof.read_rows(PROOF / "results.csv")}
        for scenario in self.proof.SCENARIOS:
            for seed in (1, 2):
                fresh = self.proof.one_dataset(("regression", scenario, seed))
                for arm, _ in self.proof.ARMS:
                    self.assertAlmostEqual(float(rows[scenario, seed][f"{arm}_effect"]),
                                           fresh[f"{arm}_effect"], delta=2e-4, msg=f"{scenario} {seed} {arm}")


if __name__ == "__main__":
    unittest.main()
