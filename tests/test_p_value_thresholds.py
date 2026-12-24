"""tfcausalimpact's p_value is one tail, so templates must double it before a threshold."""
import re
import types
import unittest
from pathlib import Path

PLUGIN = Path(__file__).resolve().parents[1] / "plugins/causal-impact-campaign"
RAW_COMPARISON = re.compile(r"(?<!2 \* )(?:ci|\['ci'\])\.p_value\s*(?:<|<=|>|>=)\s*0\.")


class Thresholds(unittest.TestCase):
    def test_no_template_compares_the_one_tail_value_with_a_threshold(self):
        docs = [PLUGIN / "SKILL.md", *sorted((PLUGIN / "references").glob("*.md"))]
        for doc in docs:  # the templates and thresholds live in the references too
            self.assertEqual(RAW_COMPARISON.findall(doc.read_text()), [], doc.name)

    def test_probability_of_a_positive_effect_follows_the_sign(self):
        text = (PLUGIN / "references/code_templates.md").read_text()
        code = re.search(r"'probPos': (round\(.*?, 1\)),", text, re.S)[1]
        for effect, expected in ((500, 97.0), (-500, 3.0)):
            space = {"s": types.SimpleNamespace(loc={("abs_effect", "cumulative"): effect}),
                     "result": {"ci": types.SimpleNamespace(p_value=0.03)}}
            self.assertEqual(eval(code, space), expected)


if __name__ == "__main__":
    unittest.main()
