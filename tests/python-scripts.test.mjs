/**
 * Runs the Python tests for the shipped scripts, so `npm test` and CI cover them.
 * Tests that need pandas are skipped when pandas is not installed; CI installs it.
 */
import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..");

describe("Python scripts", () => {
  it("unit tests pass", () => {
    const run = spawnSync("python3", ["-B", "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py"], {
      cwd: ROOT,
      encoding: "utf-8",
    });
    assert.equal(run.status, 0, `${run.stdout}\n${run.stderr}`);
  });
});
