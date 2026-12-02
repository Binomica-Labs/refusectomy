"""Release metadata stays in step with the package."""
import json
import os
import re
import sys
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
import refusectomy  # noqa: E402


def read(name):
    with open(os.path.join(REPO, name), encoding="utf-8") as fh:
        return fh.read()


class Metadata(unittest.TestCase):
    def test_citation_version_matches_the_package(self):
        self.assertEqual(re.search(r"^version:\s*(\S+)", read("CITATION.cff"), re.M).group(1),
                         refusectomy.__version__)

    def test_changelog_leads_with_the_current_version(self):
        first = re.search(r"^## (\S+)", read("CHANGELOG.md"), re.M).group(1)
        self.assertEqual(first, refusectomy.__version__)

    def test_citation_release_date_is_the_changelogs(self):
        head = re.search(r"^## \S+ \S+ (\d{4}-\d{2}-\d{2})", read("CHANGELOG.md"), re.M)
        self.assertIsNotNone(head, "the top CHANGELOG heading carries no release date")
        cited = re.search(r"^date-released:\s*'?(\d{4}-\d{2}-\d{2})'?", read("CITATION.cff"), re.M)
        self.assertEqual(cited.group(1), head.group(1))

    def test_python_floor_is_stated_once_and_consistently(self):
        floor = re.search(r'requires-python\s*=\s*">=(\d+\.\d+)"', read("pyproject.toml")).group(1)
        self.assertIn(f"Python {floor} or newer", read("README.md"))
        # The plugin's own description is what Claude Code shows before anyone reads the
        # README; it once said 3.10 after the floor had moved to 3.9.
        plugin = json.loads(read(os.path.join(".claude-plugin", "plugin.json")))
        self.assertIn(f"Python {floor} or newer", plugin["description"])
        self.assertIn(f"Python {floor} or newer", read(os.path.join("hooks", "refusectomy.ts")))
        for other in re.findall(r"Python (\d+\.\d+)\+?", read("README.md") + plugin["description"]):
            self.assertEqual(other, floor, f"Python {other} is stated beside the floor {floor}")
        # ... and the engine itself must still run there: the plugin probes for it.
        self.assertIn(f"sys.version_info < ({floor.replace('.', ', ')})",
                      read(os.path.join("hooks", "refusectomy.ts")))

    def test_every_python_claimed_is_one_ci_tests(self):
        claimed = re.findall(r'Python :: (3\.\d+)"', read("pyproject.toml"))
        matrix = re.search(r"^\s*python:\s*\[(.*?)\]", read(os.path.join(".github", "workflows", "test.yml")),
                           re.M).group(1)
        tested = re.findall(r"'(3\.\d+)'", matrix)
        floor = re.search(r'requires-python\s*=\s*">=(\d+\.\d+)"', read("pyproject.toml")).group(1)
        self.assertEqual(claimed, tested)
        self.assertEqual(claimed[0], floor)

    def test_every_readme_link_works_on_pypi_too(self):
        # PyPI renders the README with no repository around it and no heading anchors: a
        # relative link or a bare #anchor there leads nowhere.
        links = re.findall(r"\]\(([^)]+)\)", read("README.md"))
        self.assertTrue(links)
        self.assertEqual([u for u in links if not u.startswith(("https://", "http://"))], [])

    def test_the_plugin_declares_that_it_reaches_no_network_host(self):
        # The README says nothing here sends requests of its own; the manifest says so too,
        # where Claude Code's plugin checks read it.
        plugin = json.loads(read(os.path.join(".claude-plugin", "plugin.json")))
        self.assertEqual(plugin.get("network"), {"hosts": []})


if __name__ == "__main__":
    unittest.main()
