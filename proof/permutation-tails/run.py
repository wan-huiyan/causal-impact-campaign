#!/usr/bin/env python3
"""How often each permutation p-value passes a 5% test when nothing happened. Standard library only.

    python3 run.py > output.txt
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))
import test_permutation_pvalue as checks  # noqa: E402  (same simulation as the test)


def one_tail(real_effect, null_effects):
    """The function before version 2.5.0."""
    valid = [e for e in null_effects if e is not None]
    n_extreme = sum(1 for e in valid if e >= abs(real_effect))
    return (n_extreme + 1) / (len(valid) + 1)


fixed = checks.compute_permutation_pvalue
print("SIMULATED no-effect data. Share of runs with p <= 0.05 (should be 5%).")
print(f"{checks.N_RUNS} runs, {checks.N_SHUFFLES} shuffles each.\n")
print(f"  {'function':<28}{'all runs':>10}{'negative effects only':>24}")
for name, function in (("before 2.5.0 (one tail)", one_tail), ("current (both tails)", fixed)):
    checks.compute_permutation_pvalue = function
    print(f"  {name:<28}{checks.pass_rate(1):>10.1%}{checks.pass_rate(2, sign=-1):>24.1%}")
