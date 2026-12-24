"""Every CausalPy example must take the prepared table. Fed the raw one, it skips the data checks the skill opens with."""
import re
import unittest
from pathlib import Path

SKILL = Path(__file__).resolve().parents[1] / "plugins/causal-impact-campaign"


class Examples(unittest.TestCase):
    def test_causalpy_examples_take_the_prepared_table(self):
        seen = 0
        for page in [SKILL / "SKILL.md", *sorted((SKILL / "references").glob("*.md"))]:
            for call in re.findall(r"cp\.InterruptedTimeSeries\(\n(.*?)treatment_time", page.read_text(encoding="utf-8"), re.S):
                seen += 1
                first = [line.strip() for line in call.splitlines() if not line.strip().startswith("#")][0]
                self.assertRegex(first, r"^data\.assign\(.*\.dropna\(subset=\[\"revenue\"\]\),$", page.name)
        self.assertGreaterEqual(seen, 3)


if __name__ == "__main__":
    unittest.main()
