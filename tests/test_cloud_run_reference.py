"""Checks the code and commands in references/cloud_run.md. Standard library only."""
import re
import tempfile
import unittest
from pathlib import Path

DOC = Path(__file__).resolve().parents[1] / "plugins/causal-impact-campaign/references/cloud_run.md"
TEXT = DOC.read_text()


def planner():
    block = next(b for b in re.findall(r"```python\n(.*?)```", TEXT, re.S) if b.startswith("# plan_runs.py"))
    space = {}
    exec(block, space)
    return space


class CloudRunReference(unittest.TestCase):
    def test_one_finished_shuffle_does_not_mark_the_spec_done(self):
        names = ["results/v1/spec_a/shuffle_0.json", "results/v1/spec_a/shuffle_2.json",
                 "results/v0/spec_a/shuffle_1.json"]  # v0 is an older data or code version
        runs = planner()["missing_runs"](["a", "b"], 3, names, "v1")
        self.assertEqual(runs, [("a", 1), ("b", 0), ("b", 1), ("b", 2)])

    def test_version_changes_when_data_or_config_changes(self):
        version_id = planner()["version_id"]
        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder) / "data.csv"
            data.write_text("1")
            first = version_id([data], {"seasons": 7})
            self.assertNotEqual(first, version_id([data], {"seasons": 14}))
            data.write_text("2")
            self.assertNotEqual(first, version_id([data], {"seasons": 7}))

    def test_more_shuffles_keep_the_earlier_dates(self):
        shuffle_date = planner()["shuffle_date"]
        days = list(range(200))
        first = [shuffle_date(days, i) for i in range(30)]
        self.assertEqual(first, [shuffle_date(days, i) for i in range(80)][:30])
        self.assertEqual(len({shuffle_date(days, i) for i in range(80)}), 80)

    def test_execute_uses_update_env_vars(self):
        commands = re.findall(r"gcloud run jobs execute[^\n]*(?:\\\n[^\n]*)*", TEXT)
        self.assertTrue(commands)
        for command in commands:
            self.assertNotIn("--set-env-vars", command)


if __name__ == "__main__":
    unittest.main()
