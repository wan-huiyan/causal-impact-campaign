"""Checks the code and commands in references/cloud_run.md. Standard library only."""
import contextlib
import io
import json
import os
import re
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

DOC = Path(__file__).resolve().parents[1] / "plugins/causal-impact-campaign/references/cloud_run.md"
TEXT = DOC.read_text()


def block(name):
    return next(b for b in re.findall(r"```python\n(.*?)```", TEXT, re.S) if b.startswith(f"# {name}"))


def planner():
    space = {}
    exec(block("plan_runs.py"), space)
    return space


def fake_storage(files):
    """Just enough of google.cloud.storage, backed by the `files` dict."""
    class Blob:
        def __init__(self, name):
            self.name = name

        def upload_from_string(self, text, content_type=None):
            files[self.name] = text

        def download_as_text(self):
            return files[self.name]

    class Client:
        def bucket(self, _name):
            return types.SimpleNamespace(blob=Blob)

        def list_blobs(self, _bucket, prefix):
            return [Blob(n) for n in files if n.startswith(prefix)]

    cloud = types.ModuleType("google.cloud")
    cloud.storage = types.SimpleNamespace(Client=Client)
    google = types.ModuleType("google")
    google.cloud = cloud
    return {"google": google, "google.cloud": cloud}


class CloudRunReference(unittest.TestCase):
    def test_one_finished_shuffle_does_not_mark_the_spec_done(self):
        names = ["results/v1/spec_a/shuffle_0.json", "results/v1/spec_a/shuffle_2.json",
                 "results/v0/spec_a/shuffle_1.json"]  # v0 is an older data or code version
        runs = planner()["missing_runs"](["a", "b"], 3, names, "v1")
        self.assertEqual(runs, [("a", 1), ("b", 0), ("b", 1), ("b", 2)])

    def test_number_spec_ids_are_matched_too(self):
        names = ["results/v1/spec_0/shuffle_0.json"]
        self.assertEqual(planner()["missing_runs"]([0, 1], 1, names, "v1"), [(1, 0)])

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

    def test_cost_function_gives_the_rows_of_the_cost_table(self):
        run_cost = planner()["run_cost"]
        rows = re.findall(r"^\| (\d+) \| (\d) vCPU, (\d) GiB \| (\d+) (min|s)\b[^|]*\| \$([\d.]+) \|$",
                          TEXT, re.M)
        self.assertEqual(len(rows), 4)
        for tasks, vcpu, gib, length, unit, price in rows:
            seconds = int(length) * (60 if unit == "min" else 1)
            self.assertEqual(f"{run_cost(int(tasks), seconds, int(vcpu), int(gib)):.2f}", price)

    def test_submit_prices_only_the_missing_runs_before_uploading(self):
        files = {}
        modules = fake_storage(files)
        modules["plan_runs"] = types.SimpleNamespace(**planner())
        out = io.StringIO()
        seen_at_upload = []

        class Recording(dict):
            def __setitem__(self, name, text):
                seen_at_upload.append(out.getvalue())
                super().__setitem__(name, text)

        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(sys.modules, modules):
            before = os.getcwd()
            os.chdir(folder)
            try:
                Path("data.csv").write_text("1")
                Path("cloud_run_task.py").write_text("code")
                version = planner()["version_id"](["data.csv", "cloud_run_task.py"], {})
                recorded = Recording()
                modules = fake_storage(recorded)
                dict.update(recorded, {f"results/{version}/spec_a/shuffle_{i}.json": "{}"
                                       for i in range(10)})
                submit = {"BUCKET": "b", "spec_ids": ["a"], "n_shuffles": 60, "config": {},
                          "seconds_per_task": 120}
                with mock.patch.dict(sys.modules, modules), contextlib.redirect_stdout(out):
                    exec(block("submit.py"), submit)
            finally:
                os.chdir(before)
        # 50 missing of 60: the 50-task, 2 vCPU, 4 GiB, 2 min row
        self.assertEqual(len(seen_at_upload), 1)
        self.assertIn("List price for the 50 missing runs: $0.32", seen_at_upload[0])

    def test_priced_size_matches_the_job_that_is_created(self):
        cpu = re.search(r"--cpu (\d+)", TEXT)[1]
        memory = re.search(r"--memory (\d+)Gi", TEXT)[1]
        self.assertIn(f"vcpu={cpu}, gib={memory})", block("submit.py"))

    def test_submit_then_run_each_task_once(self):
        files = {}
        modules = fake_storage(files)
        modules["plan_runs"] = types.SimpleNamespace(**planner())
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(sys.modules, modules):
            before = os.getcwd()
            os.chdir(folder)
            try:
                Path("data.csv").write_text("1")
                Path("cloud_run_task.py").write_text("code")
                submit = {"BUCKET": "b", "spec_ids": ["a"], "n_shuffles": 3, "config": {},
                          "seconds_per_task": 30}
                with contextlib.redirect_stdout(io.StringIO()):
                    exec(block("submit.py"), dict(submit))
                plan = next(n for n in files if n.startswith("plans/"))
                version = plan[len("plans/"):-len(".json")]
                for index in range(len(json.loads(files[plan]))):
                    env = {"CLOUD_RUN_TASK_INDEX": str(index), "GCS_BUCKET": "b", "VERSION": version}
                    task = {"__name__": "task"}
                    with mock.patch.dict(os.environ, env):
                        exec(block("cloud_run_task.py"), task)
                        task["run_experiment"] = lambda spec_id, shuffle: {"effect": shuffle}
                        task["main"]()
                self.assertEqual(sum(n.startswith(f"results/{version}/") for n in files), 3)
                with self.assertRaises(SystemExit), contextlib.redirect_stdout(io.StringIO()):
                    exec(block("submit.py"), dict(submit))  # nothing left to run
            finally:
                os.chdir(before)

    def test_execute_uses_update_env_vars(self):
        commands = re.findall(r"gcloud run jobs execute(?:[^\n]*\\\n)*[^\n]*", TEXT)
        self.assertTrue(commands)
        for command in commands:
            self.assertNotIn("--set-env-vars", command)


if __name__ == "__main__":
    unittest.main()
