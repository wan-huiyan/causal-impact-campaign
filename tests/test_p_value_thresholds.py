"""tfcausalimpact's p_value is one tail, so templates must double it before a threshold."""
import re
import unittest
from pathlib import Path

PLUGIN = Path(__file__).resolve().parents[1] / "plugins/causal-impact-campaign"
RAW_COMPARISON = re.compile(r"(?<!2 \* )(?:ci|\['ci'\])\.p_value\s*(?:<|<=|>|>=)\s*0\.")


class Thresholds(unittest.TestCase):
    def test_no_template_compares_the_one_tail_value_with_a_threshold(self):
        for name in ("SKILL.md", "references/code_templates.md"):
            found = RAW_COMPARISON.findall((PLUGIN / name).read_text())
            self.assertEqual(found, [], name)


if __name__ == "__main__":
    unittest.main()
