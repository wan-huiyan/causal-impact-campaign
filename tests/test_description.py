"""Claude Code cuts a skill description at 1,536 characters in the skill listing; what follows is never seen."""
import re
import textwrap
import unittest
from pathlib import Path

SKILL = Path(__file__).resolve().parents[1] / "plugins/causal-impact-campaign/SKILL.md"
CAP = 1536


class Description(unittest.TestCase):
    def test_the_whole_description_survives_the_listing_cap(self):
        block = re.search(r"^description: \|\n((?:  .*\n)+)", SKILL.read_text(), re.M)[1]
        shown = textwrap.dedent(block)[:CAP]
        self.assertIn("masked days", shown)
        self.assertIn("general analytics dashboards.", shown)  # the end of the NOT-for list


if __name__ == "__main__":
    unittest.main()
