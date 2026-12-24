"""proof/rerun runs the code printed in cloud_run.md: its committed output must still be what it prints."""
import io
import shutil
import unittest
from pathlib import Path

PROOF = Path(__file__).resolve().parents[1] / "proof/rerun"


@unittest.skipUnless(shutil.which("bash"), "needs bash")
class RerunProof(unittest.TestCase):
    def test_only_missing_or_stale_tasks_run_and_the_output_is_current(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location("rerun_proof", PROOF / "run.py")
        proof = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(proof)
        out = io.StringIO()
        proof.report(out)  # asserts what was submitted at each step
        self.assertEqual(out.getvalue(), (PROOF / "output.txt").read_text())


if __name__ == "__main__":
    unittest.main()
