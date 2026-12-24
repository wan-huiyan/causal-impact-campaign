#!/usr/bin/env python3
"""Kill some of 30 shuffles, rerun, change an input, rerun: what gets submitted, and what it costs.

The code under test is the code printed in references/cloud_run.md: this script takes the
plan_runs.py, submit.py and cloud_run_task.py blocks and the `gcloud run jobs execute` command
out of that file and runs them. Cloud Run and Cloud Storage are STAND-INS on this machine: each
task is a real process that writes into a local folder, and "killed" means the process got
SIGKILL while it was working. No cloud account is used and nothing is billed. Dollar figures are
list prices worked out by the page's own formula for an assumed time per task.

    python3 run.py > output.txt                  # standard library only
    python3 run.py --write-cloud-files FOLDER    # files for a real run on your own project
"""
import argparse
import contextlib
import io
import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOC = HERE.parents[1] / "plugins/causal-impact-campaign/references/cloud_run.md"
SHUFFLES, KILLED = 30, (3, 4, 11, 17, 22, 26, 29)  # which task numbers die; fixed beforehand
SECONDS_PER_TASK = 120  # assumed, for the price. Time one real task and use your own.


def block(language, start):
    """The first fenced block of this language in cloud_run.md that starts with `start`."""
    for body in re.findall(rf"```{language}\n(.*?)```", DOC.read_text(), re.S):
        if body.startswith(start):
            return body
    raise SystemExit(f"cloud_run.md has no {language} block starting {start!r}")


def execute_command():
    found = re.search(r"^gcloud run jobs execute(?:[^\n]*\\\n)*[^\n]*", DOC.read_text(), re.M)
    if not found:
        raise SystemExit("cloud_run.md has no `gcloud run jobs execute` command")
    return found.group(0)


# ---------------------------------------------------------------- stand-ins

STORAGE = '''"""Stand-in for google.cloud.storage: blobs are files under $STANDIN_ROOT."""
import os
from pathlib import Path


class Blob:
    def __init__(self, root, name):
        self.path, self.name = root / name, name

    def upload_from_string(self, text, content_type=None):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        part = self.path.with_name(self.path.name + ".part")
        part.write_text(text)
        os.replace(part, self.path)  # a blob is there whole or not at all

    def download_as_text(self):
        return self.path.read_text()


class Client:
    def bucket(self, name):
        root = Path(os.environ["STANDIN_ROOT"]) / name
        return type("Bucket", (), {"blob": lambda _self, blob: Blob(root, blob)})()

    def list_blobs(self, name, prefix=""):
        root = Path(os.environ["STANDIN_ROOT"]) / name
        names = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
        return [Blob(root, n) for n in names if n.startswith(prefix) and not n.endswith(".part")]
'''

# One task. The published cloud_run_task.py leaves run_experiment to you; this is ours.
TASK = '''"""One stand-in Cloud Run task: the published cloud_run_task.py with a run_experiment."""
import csv
import datetime as dt
import os
import time
from pathlib import Path

import plan_runs

task = {"__name__": "task"}
exec(Path("cloud_run_task.py").read_text(), task)


def run_experiment(spec_id, shuffle):
    """A real, small placebo: mean sales in the 14 days from a fake date against the 56 before."""
    with open("data.csv", newline="") as handle:
        sales = [float(row["sales"]) for row in csv.DictReader(handle)]
    fake = plan_runs.shuffle_date(list(range(56, len(sales) - 14)), shuffle)
    Path("started", os.environ["CLOUD_RUN_TASK_INDEX"]).touch()
    time.sleep(float(os.environ.get("TASK_WAIT", "0")))  # where a slow fit would be
    before, after = sales[fake - 56:fake], sales[fake:fake + 14]
    return {"spec": spec_id, "shuffle": shuffle, "fake_day": fake,
            "effect": round(sum(after) / len(after) / (sum(before) / len(before)) - 1, 6)}


task["run_experiment"] = run_experiment
task["main"]()
'''

# Stands in for `gcloud run jobs execute`: starts one process per task and kills the chosen ones.
GCLOUD = '''#!{python}
import json, os, signal, subprocess, sys, time
from pathlib import Path

args = sys.argv[1:]
assert args[:3] == ["run", "jobs", "execute"], args
tasks = int(args[args.index("--tasks") + 1])
env = dict(os.environ, **dict(p.split("=", 1) for p in args[args.index("--update-env-vars") + 1].split(",")))
kill = {{int(i) for i in os.environ.get("KILL_TASKS", "").split(",") if i}}
Path("started").mkdir(exist_ok=True)
running = {{}}
for index in range(tasks):
    running[index] = subprocess.Popen(
        [sys.executable, "-B", "task.py"],
        env=dict(env, CLOUD_RUN_TASK_INDEX=str(index), TASK_WAIT="60" if index in kill else "0"))
for index in sorted(kill & set(running)):
    deadline = time.time() + 30
    while not Path("started", str(index)).exists():
        assert time.time() < deadline and running[index].poll() is None, "task never started"
        time.sleep(0.01)
    running[index].send_signal(signal.SIGKILL)
codes = [p.wait() for p in running.values()]
with open("executions.jsonl", "a") as log:
    log.write(json.dumps({{"started": tasks, "succeeded": codes.count(0),
                          "killed": codes.count(-signal.SIGKILL)}}) + "\\n")
sys.exit(0 if all(c in (0, -signal.SIGKILL) for c in codes) else 1)
'''


class Workspace:
    """A folder holding the published blocks, the stand-ins and one data file."""

    def __init__(self, root):
        self.root = Path(root)
        files = {"plan_runs.py": block("python", "# plan_runs.py"),
                 "submit.py": block("python", "# submit.py"),
                 "cloud_run_task.py": block("python", "# cloud_run_task.py"),
                 "task.py": TASK, "standin/google/__init__.py": "", "standin/google/cloud/__init__.py": "",
                 "standin/google/cloud/storage.py": STORAGE,
                 "bin/gcloud": GCLOUD.format(python=sys.executable), "helper.py": "WINDOW = 14\n"}
        for name, text in files.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        (self.root / "bin/gcloud").chmod(0o755)
        rng = random.Random(1)
        rows = "".join(f"{day},{round(1000 * (1 + rng.gauss(0, 0.08)))}\n" for day in range(400))
        (self.root / "data.csv").write_text("day,sales\n" + rows)  # synthetic
        self.env = dict(os.environ, STANDIN_ROOT=str(self.root / "buckets"), GCS_BUCKET="my-bucket",
                        PYTHONPATH=os.pathsep.join([str(self.root / "standin"), str(self.root)]),
                        PYTHONDONTWRITEBYTECODE="1",
                        PATH=str(self.root / "bin") + os.pathsep + os.environ["PATH"])

    def submit(self, n_shuffles=SHUFFLES, kill=()):
        """Run the published submit.py, then the published execute command for what it planned."""
        values = {"BUCKET": "my-bucket", "spec_ids": ["main"], "n_shuffles": n_shuffles,
                  "config": {"pre_days": 56, "post_days": 14}, "seconds_per_task": SECONDS_PER_TASK}
        code = (f"values = {values!r}\nexec(compile(open('submit.py').read(), 'submit.py', 'exec'), values)")
        run = subprocess.run([sys.executable, "-B", "-c", code], cwd=self.root, env=self.env,
                             capture_output=True, text=True)
        said = (run.stdout + run.stderr).strip()
        found = re.search(r"^(\d+) of \d+ runs missing, version (\w+)$", said, re.M)
        if not found:
            raise SystemExit(f"submit.py failed:\n{said}")
        missing, version = int(found[1]), found[2]
        done = {"missing": missing, "version": version, "said": said, "started": 0, "succeeded": 0,
                "killed": 0, "tasks": []}
        if missing:
            done["tasks"] = [shuffle for _, shuffle in self.read(f"plans/{version}.json")]
            command = (execute_command().replace("N_MISSING", str(missing))
                       .replace("abc123def456", version))
            shutil.rmtree(self.root / "started", ignore_errors=True)
            subprocess.run(["bash", "-c", command], cwd=self.root, check=True,
                           env=dict(self.env, KILL_TASKS=",".join(map(str, kill))))
            done.update(json.loads((self.root / "executions.jsonl").read_text().splitlines()[-1]))
        return done

    def read(self, name):
        return json.loads((self.root / "buckets/my-bucket" / name).read_text())

    def results(self, version):
        folder = self.root / "buckets/my-bucket/results" / version / "spec_main"
        return {int(p.stem.split("_")[1]): json.loads(p.read_text()) for p in folder.glob("shuffle_*.json")}

    def change(self, name, old, new):
        path = self.root / name
        text = path.read_text()
        assert old in text, f"{old!r} is not in {name}"
        path.write_text(text.replace(old, new, 1))


def price(tasks):
    space = {}
    exec(block("python", "# plan_runs.py"), space)
    return space["run_cost"](tasks, SECONDS_PER_TASK, vcpu=2, gib=4) if tasks else 0.0


def report(out=sys.stdout):
    say = lambda text="": print(text, file=out)

    def step(title, done, asked=SHUFFLES, priced=True):
        say(f"\n{title}")
        say(textwrap.indent(done["said"], "  submit.py: "))
        say(f"  tasks started {done['started']}, finished {done['succeeded']}, killed {done['killed']}")
        if priced:
            say(f"  list price of what was submitted ${price(done['missing']):.4f}; all {asked} would be "
                f"${price(asked):.4f}; not spent ${price(asked) - price(done['missing']):.4f}")

    say("STAND-IN for Cloud Run Jobs and Cloud Storage: local processes and a local folder. Synthetic data.")
    say(f"{SHUFFLES} shuffles, priced at 2 vCPU, 4 GiB and {SECONDS_PER_TASK} s a task (assumed).")
    say("A real run also bills the time a killed task ran, and retries it once. Neither is counted.")
    with tempfile.TemporaryDirectory() as folder, tempfile.TemporaryDirectory() as other:
        work = Workspace(folder)
        first = work.submit(kill=KILLED)
        step(f"1. First run; {len(KILLED)} tasks are killed while working", first)
        assert first["killed"] == len(KILLED) and len(work.results(first["version"])) == SHUFFLES - len(KILLED)

        second = work.submit()
        step("2. Run again, nothing changed", second)
        assert sorted(second["tasks"]) == sorted(KILLED), "only the killed shuffles may run again"
        resumed = work.results(first["version"])

        clean = Workspace(other)
        clean_run = clean.submit()
        assert resumed == clean.results(clean_run["version"]), "resumed results differ from an unbroken run"
        say(f"  the {len(resumed)} results equal those of a run that nothing killed")

        step("3. Run again, nothing changed", work.submit())

        work.change("data.csv", "\n200,", "\n200,9")
        changed = work.submit()
        step("4. One value in data.csv is changed: every shuffle read that file, so all are stale", changed)
        assert changed["missing"] == SHUFFLES and changed["version"] != first["version"]

        work.change("data.csv", "\n200,9", "\n200,")
        back = work.submit()
        step("5. The value is put back: the first results are valid again", back)
        assert back["missing"] == 0 and back["version"] == first["version"]

        more = work.submit(n_shuffles=40)
        step("6. Ask for 40 shuffles instead of 30", more, asked=40)
        assert sorted(more["tasks"]) == list(range(30, 40))
        now = work.results(first["version"])
        assert all(now[i] == resumed[i] for i in range(SHUFFLES)), "earlier shuffles must not move"

        work.change("helper.py", "14", "28")
        unlisted = work.submit(n_shuffles=40)
        step("7. A LIMIT: a file that is not in the list given to version_id is changed", unlisted,
             priced=False)
        assert unlisted["missing"] == 0
        say("  nothing was submitted, so the old results would be read as if they were current.")
        say("  List every file the result depends on. A data file baked into the image also needs the")
        say("  image rebuilt, or the tasks compute from the old copy under the new version.")


# ---------------------------------------------------------------- a real run

REAL_TASK = '''# One placebo fit per task: a fake 14-day campaign in the history before the real one.
import json
import math

import pandas as pd
import plan_runs


def run_experiment(spec_id, shuffle):
    from causalimpact import CausalImpact

    df = pd.read_csv("data.csv", parse_dates=["date"]).set_index("date").asfreq("D")
    df = df.loc[:"2025-10-31"]  # history before the masked months: nothing happened here
    days = list(df.index[200:-14])
    start = plan_runs.shuffle_date(days, shuffle)
    before = start - pd.Timedelta(days=1)
    ci = CausalImpact(df[["sales", "visits"]], [str(df.index[0].date()), str(before.date())],
                      [str(start.date()), str((start + pd.Timedelta(days=13)).date())],
                      model_args={"nseasons": 7, "standardize": True, "fit_method": "vi"})
    effect = float(ci.summary_data.loc["rel_effect", "average"])
    return {"spec": spec_id, "shuffle": shuffle, "start": str(start.date()),
            "effect": None if math.isnan(effect) else effect}


'''


def write_cloud_files(folder):
    """The published blocks plus a placebo run_experiment, ready for `gcloud builds submit`."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    submit = block("python", "# submit.py")
    settings = ('BUCKET, spec_ids, n_shuffles = "CHANGE_ME_BUCKET", ["main"], 20\n'
                'config, seconds_per_task = {"days": 14}, 120\n\n')
    for name, text in {
        "plan_runs.py": block("python", "# plan_runs.py"),
        "submit.py": submit.replace("import json\n", "import json\n" + settings, 1),
        "cloud_run_task.py": REAL_TASK + block("python", "# cloud_run_task.py"),
        "Dockerfile": block("dockerfile", "FROM"),
        "requirements.txt": (HERE.parent / "date-mask/requirements.txt").read_text()
        + "google-cloud-storage\nsetuptools\n",  # setuptools: distutils on Python 3.12
    }.items():
        (folder / name).write_text(text)
    shutil.copy(HERE.parent / "date-mask/data.csv", folder / "data.csv")  # synthetic
    print(f"Written to {folder}. Set BUCKET in submit.py, then follow references/cloud_run.md.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write-cloud-files", metavar="FOLDER")
    args = parser.parse_args()
    if args.write_cloud_files:
        write_cloud_files(args.write_cloud_files)
    else:
        report()
