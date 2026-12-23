"""Run: python3 -m unittest discover -s tests -p 'test_*.py'  (needs pandas)"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugins/causal-impact-campaign/scripts"))

try:
    import pandas as pd

    from prepare_model_data import prepare_model_data
except ImportError:
    pd = None


@unittest.skipIf(pd is None, "pandas is not installed")
class PrepareModelData(unittest.TestCase):
    def setUp(self):
        dates = pd.date_range("2025-01-01", periods=10, freq="D")
        frame = pd.DataFrame({"date": dates, "sales": range(100, 110), "visits": range(10, 20)})
        self.masked = frame.drop(index=[3, 4, 5])  # what a date mask hands over

    def test_masked_days_do_not_become_zero_sales(self):
        out = prepare_model_data(self.masked, "date", "sales", ["visits"])
        self.assertEqual(len(out), 10)  # still a regular daily index
        self.assertEqual(int(out["sales"].isna().sum()), 3)
        self.assertEqual(int((out["sales"] == 0).sum()), 0)

    def test_covariates_have_no_gaps(self):
        out = prepare_model_data(self.masked, "date", "sales", ["visits"])
        self.assertEqual(int(out["visits"].isna().sum()), 0)

    def test_zero_fill_only_when_asked(self):
        out = prepare_model_data(self.masked, "date", "sales", ["visits"], missing_day_means_zero=True)
        self.assertEqual(int((out["sales"] == 0).sum()), 3)

    def test_zero_fill_leaves_unreadable_values_missing(self):
        frame = self.masked.astype({"sales": object}).reset_index(drop=True)
        frame.loc[0, "sales"] = "n/a"  # the row is there, so it does not mean zero sales
        out = prepare_model_data(frame, "date", "sales", ["visits"], missing_day_means_zero=True)
        self.assertEqual(int(out["sales"].isna().sum()), 1)
        self.assertEqual(int((out["sales"] == 0).sum()), 3)


if __name__ == "__main__":
    unittest.main()
