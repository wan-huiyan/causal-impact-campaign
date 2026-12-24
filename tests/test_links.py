"""SKILL.md sends the reader to references: every relative link and anchor must exist."""
import re
import unittest
from pathlib import Path

PLUGIN = Path(__file__).resolve().parents[1] / "plugins/causal-impact-campaign"
DOCS = [PLUGIN / "SKILL.md", *sorted((PLUGIN / "references").glob("*.md"))]
FENCE = re.compile(r"^```.*?^```", re.S | re.M)


def anchors(path):
    """Heading anchors as GitHub makes them."""
    headings = re.findall(r"^#{1,6} +(.*)$", FENCE.sub("", path.read_text()), re.M)
    return {re.sub(r"[^\w\- ]", "", h.strip().lower()).replace(" ", "-") for h in headings}


class Links(unittest.TestCase):
    def test_every_relative_link_and_anchor_resolves(self):
        broken, seen = [], 0
        for doc in DOCS:
            for link in re.findall(r"\]\(([^)\s]+)\)", FENCE.sub("", doc.read_text())):
                if link.startswith(("http:", "https:", "mailto:")):
                    continue
                seen += 1
                name, _, anchor = link.partition("#")
                target = (doc.parent / name).resolve() if name else doc
                if not target.is_file() or (anchor and anchor not in anchors(target)):
                    broken.append(f"{doc.name}: {link}")
        self.assertGreater(seen, 20)
        self.assertEqual(broken, [])

    def test_skill_md_names_every_reference_and_each_says_when_to_read_it(self):
        skill = (PLUGIN / "SKILL.md").read_text()
        for doc in DOCS[1:]:
            self.assertIn(f"](references/{doc.name}", skill)
            self.assertIn("**Read this when:**", "\n".join(doc.read_text().split("\n")[:4]), doc.name)


if __name__ == "__main__":
    unittest.main()
