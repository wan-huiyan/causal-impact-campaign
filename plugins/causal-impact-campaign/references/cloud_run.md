# Running many fits on Cloud Run Jobs

**Read this when:** you have many independent fits to run: shuffles, placebo windows or a specification grid.

For permutation shuffles, placebo windows and specification grids: many independent Python runs.
`proof/rerun/` in the repo runs the blocks below against a local stand-in: kill, rerun, change an input.
For the basics of Cloud Run Jobs, read Google's
[cloud-run-basics skill](https://github.com/google/skills/tree/main/skills/cloud/cloud-run-basics).
This file holds only what that does not: submitting only what is missing, the runner, collecting
results, the PyMC compiler, the upload trap and the cost sum.

## 1. Submit only what is missing

Put a data and code version in the result path, count the finished shuffles for each spec, price
the rest and submit only those. A changed data file, script or config gives a new version, so old results are not
reused by mistake. A spec with 29 of 30 shuffles gets one more task, not zero.

```python
# plan_runs.py
import hashlib
import json
import random
import re
from pathlib import Path


def version_id(paths, config):
    """Hash of the input data, the code and the config. List every file the result depends on."""
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode())
    for path in sorted(paths):
        digest.update(Path(path).read_bytes())
    return digest.hexdigest()[:12]


def missing_runs(spec_ids, n_shuffles, existing_names, version):
    """Every (spec_id, shuffle) with no result file under this version."""
    pattern = re.compile(rf"results/{version}/spec_(.+)/shuffle_(\d+)\.json$")
    done = {(m[1], int(m[2])) for m in map(pattern.search, existing_names) if m}
    return [(s, i) for s in spec_ids for i in range(n_shuffles) if (str(s), i) not in done]


def run_cost(tasks, seconds, vcpu, gib):
    """List price in dollars: the formula under "Cost" below. Retries are not counted."""
    return tasks * max(seconds, 60) * (vcpu * 0.0000216 + gib * 0.0000024)


def shuffle_date(candidates, shuffle, seed=42):
    """Fake date number `shuffle`. Stays the same when you later ask for more shuffles."""
    return random.Random(seed).sample(candidates, len(candidates))[shuffle]
```

```python
# submit.py  (set BUCKET, spec_ids, n_shuffles, config and seconds_per_task for your run first)
import json

from google.cloud import storage

from plan_runs import missing_runs, run_cost, version_id

client = storage.Client()
version = version_id(["data.csv", "cloud_run_task.py"], config)
names = [b.name for b in client.list_blobs(BUCKET, prefix=f"results/{version}/")]
runs = missing_runs(spec_ids, n_shuffles, names, version)

# Show the count and the price before spending anything
print(f"{len(runs)} of {len(spec_ids) * n_shuffles} runs missing, version {version}")
if not runs:
    raise SystemExit("Nothing to submit")
# 2 vCPU and 4 GiB are the --cpu and --memory of the job below. seconds_per_task: time one task.
cost = run_cost(len(runs), seconds_per_task, vcpu=2, gib=4)
print(f"List price for the {len(runs)} missing runs: ${cost:.2f} "
      f"({seconds_per_task} s each, no retries)")

client.bucket(BUCKET).blob(f"plans/{version}.json").upload_from_string(json.dumps(runs))
```

Do not run `submit.py` again while an execution is still going: it rewrites the plan those tasks read.
Keep `n_shuffles` no higher than the number of candidate dates. One execution takes at most 10,000 tasks, so
split a longer list.

## 2. Runner

Each task reads its own line of the plan by `CLOUD_RUN_TASK_INDEX` (0 to tasks - 1).

```python
# cloud_run_task.py
import json
import os

from google.cloud import storage

INDEX = int(os.environ.get("CLOUD_RUN_TASK_INDEX", "0"))
BUCKET = os.environ["GCS_BUCKET"]
VERSION = os.environ["VERSION"]


def main():
    bucket = storage.Client().bucket(BUCKET)
    runs = json.loads(bucket.blob(f"plans/{VERSION}.json").download_as_text())
    if INDEX >= len(runs):
        return
    spec_id, shuffle = runs[INDEX]
    result = run_experiment(spec_id, shuffle)  # your code; returns a dict
    # Written only on success, so a failed task shows up as missing next time.
    bucket.blob(f"results/{VERSION}/spec_{spec_id}/shuffle_{shuffle}.json").upload_from_string(
        json.dumps(result), content_type="application/json")


if __name__ == "__main__":
    main()
```

BSTS can return NaN. `json.dumps` writes it as `NaN`, which strict JSON readers reject, so turn NaN
into `None` before writing.

## 3. Build and run

```dockerfile
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
CMD ["python", "cloud_run_task.py"]
```

```bash
IMAGE=europe-west2-docker.pkg.dev/PROJECT_ID/REPO/IMAGE_NAME:latest
gcloud builds submit --tag "$IMAGE" --region europe-west2

# First time
gcloud run jobs create EXPERIMENT_JOB --image "$IMAGE" --region europe-west2 \
  --memory 4Gi --cpu 2 --task-timeout 3600 --max-retries 1 \
  --set-env-vars "GCS_BUCKET=my-bucket"

# Later, after a change to the code or to a data file the image holds
gcloud run jobs update EXPERIMENT_JOB --image "$IMAGE" --region europe-west2

# Run. N_MISSING is the length of the plan. `jobs execute` takes --update-env-vars.
gcloud run jobs execute EXPERIMENT_JOB --region europe-west2 \
  --tasks N_MISSING --update-env-vars "VERSION=abc123def456"

gcloud run jobs executions list --job EXPERIMENT_JOB --region europe-west2
```

The default task timeout is 10 minutes, too short for MCMC. Raise memory if tasks are killed for
running out of it.

## 4. Collect

```python
results = [
    json.loads(b.download_as_text())
    for b in client.list_blobs(BUCKET, prefix=f"results/{version}/")
    if b.name.endswith(".json")
]
```

Check the count against `len(spec_ids) * n_shuffles` before you compute anything. For a permutation
p-value use `scripts/permutation_pvalue.py`: it compares effect sizes on both tails.

## PyMC and CausalPy images need a compiler

`python:slim` has no C++ compiler. PyTensor then warns that `g++` is not available and samples far
more slowly. Add to the Dockerfile:

```dockerfile
RUN apt-get update && apt-get install -y g++ && rm -rf /var/lib/apt/lists/*
```

tfcausalimpact and CausalPy need separate images (see `environment_gotchas.md`).

## The upload trap

Without a `.gcloudignore`, `gcloud builds submit` also skips what your `.gitignore` lists, and data
files are often listed there. The image then builds without them. Check what will be uploaded:

```bash
gcloud meta list-files-for-upload
```

If a data file is missing, write your own `.gcloudignore` that does not exclude it, or read the data
from Cloud Storage or BigQuery when the task runs.

## Cost

List prices for jobs in `europe-west2`, read 23 December 2026 from
<https://cloud.google.com/run/pricing> (choose the region on the page):

- vCPU: $0.0000216 per vCPU-second
- memory: $0.0000024 per GiB-second
- each task is billed for at least 1 minute

```
cost = tasks x max(seconds, 60) x (vCPU x 0.0000216 + GiB x 0.0000024)

50 tasks, 2 vCPU, 4 GiB, 2 min:
50 x 120 x (2 x 0.0000216 + 4 x 0.0000024) = 50 x 120 x 0.0000528 = $0.32
```

| Tasks | Size | Time per task | List price |
|---|---|---|---|
| 50 | 2 vCPU, 4 GiB | 2 min | $0.32 |
| 50 | 2 vCPU, 4 GiB | 5 min | $0.79 |
| 100 | 1 vCPU, 2 GiB | 30 s (billed as 60 s) | $0.16 |
| 200 | 2 vCPU, 4 GiB | 3 min | $1.90 |

These are sums from list prices, not billed amounts. They leave out the monthly free tier, Cloud
Build, image storage and Cloud Storage. Time one task first and use your own number. A task that
fails and is retried (`--max-retries 1`) is billed again.
