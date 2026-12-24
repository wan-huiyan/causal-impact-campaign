"""Runs the four data-preparation checks printed in SKILL.md on synthetic data."""
import contextlib
import io
import re
import unittest
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
except ImportError:
    pd = None

PLUGIN = Path(__file__).resolve().parents[1] / "plugins/causal-impact-campaign"
BLOCKS = {block.split("\n", 1)[0].removeprefix("# check: "): block
          for block in re.findall(r"```python\n(# check: .*?)```", (PLUGIN / "SKILL.md").read_text(), re.S)}


class Blocks(unittest.TestCase):
    def test_all_the_checks_are_there(self):
        self.assertEqual(list(BLOCKS), ["setup", "stale or partial days", "masked days",
                                        "covariates the campaign moved", "windows"])


@unittest.skipIf(pd is None, "pandas is not installed")
class Checks(unittest.TestCase):
    """Synthetic data: two years of daily sales, a two-week campaign, November to January dropped."""

    def names(self, **changes):
        days = pd.date_range("2024-01-01", "2026-03-15", freq="D")
        step = np.arange(len(days))
        df = pd.DataFrame({"date": days, "revenue": 1000 + step % 7 * 50, "visits": 200 + step % 7 * 10})
        masked = days[days.month.isin([11, 12, 1]) & (days < "2026-01-01")]
        names = {"SKILL_DIR": str(PLUGIN), "df": df[~df.date.isin(masked)], "COVARIATES": ["visits"],
                 "BINARY_COVARIATES": [], "PRE_START": "2024-02-01", "INTERVENTION_START": "2026-03-02",
                 "INTERVENTION_END": "2026-03-15", "ANALYSIS_END": "2026-03-15", "PULLED_AT": "2026-03-20",
                 "FULL_AFTER_DAYS": 2, "MASKED_DAYS": list(masked)}
        names.update(changes)
        return names

    def run_check(self, name, names):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            exec(BLOCKS["setup"], names)
            if name == "windows":
                exec(BLOCKS["masked days"], names)  # it makes `data`
            exec(BLOCKS[name], names)
        return out.getvalue()

    def test_clean_data_passes_every_check(self):
        names = self.names()
        printed = "".join(self.run_check(name, names) for name in list(BLOCKS)[1:])
        self.assertIn("masked days per year", printed)
        self.assertIn("visits: +0%", printed)
        self.assertIn("14 campaign days, 1 covariates", printed)
        self.assertNotIn("WARNING", printed)

    def test_a_covariate_feed_that_stopped_early_fails(self):
        names = self.names()
        names["df"] = names["df"].assign(visits=names["df"].visits.where(names["df"].date < "2026-03-10"))
        with self.assertRaisesRegex(AssertionError, "missing values"):
            self.run_check("stale or partial days", names)

    def test_a_table_that_ends_before_the_analysis_does_fails(self):
        names = self.names()
        names["df"] = names["df"][names["df"].date < "2026-03-14"]
        with self.assertRaisesRegex(AssertionError, "missing values"):
            self.run_check("stale or partial days", names)

    def test_a_last_day_that_may_still_be_filling_fails(self):
        with self.assertRaisesRegex(AssertionError, "still be filling"):
            self.run_check("stale or partial days", self.names(PULLED_AT="2026-03-16 09:00"))

    def test_masked_days_that_still_carry_sales_fail(self):
        names = self.names()
        everything = self.names(MASKED_DAYS=[])["df"]
        days = pd.DataFrame({"date": pd.date_range("2024-01-01", "2026-03-15")})
        names["df"] = days.merge(everything, how="left").fillna(0)  # dropped days come back as 0
        with self.assertRaisesRegex(AssertionError, "reach the model with a value"):
            self.run_check("masked days", names)

    def test_an_empty_mask_list_says_nothing_was_checked(self):
        self.assertIn("the mask was not checked", self.run_check("masked days", self.names(MASKED_DAYS=[])))

    def test_masked_days_outside_the_data_do_not_pass_quietly(self):
        with self.assertRaisesRegex(AssertionError, "check the dates"):
            self.run_check("masked days", self.names(MASKED_DAYS=["2019-12-25"]))

    def test_a_covariate_the_campaign_moved_is_shown(self):
        names = self.names()
        moved = names["df"].visits.where(names["df"].date < "2026-03-02", names["df"].visits * 1.5)
        names["df"] = names["df"].assign(visits=moved)
        self.assertIn("visits: +50%", self.run_check("covariates the campaign moved", names))

    def test_missing_week_before_the_campaign_is_not_compared(self):
        names = self.names()
        names["df"] = names["df"][~names["df"].date.between("2026-02-23", "2026-03-01")]
        with self.assertRaisesRegex(AssertionError, "nothing to compare"):
            self.run_check("covariates the campaign moved", names)

    def test_a_short_history_is_flagged_and_an_empty_one_fails(self):
        self.assertIn("WARNING", self.run_check("windows", self.names(PRE_START="2026-02-01")))
        with self.assertRaisesRegex(AssertionError, "no training days"):
            self.run_check("windows", self.names(PRE_START="2026-03-02"))


if __name__ == "__main__":
    unittest.main()
