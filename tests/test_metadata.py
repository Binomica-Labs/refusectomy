"""Release metadata stays in step with the package."""
import os
import re
import sys
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
import refusectomy  # noqa: E402


def read(name):
    with open(os.path.join(REPO, name)) as fh:
        return fh.read()


class Metadata(unittest.TestCase):
    def test_citation_version_matches_the_package(self):
        self.assertEqual(re.search(r"^version:\s*(\S+)", read("CITATION.cff"), re.M).group(1),
                         refusectomy.__version__)

    def test_changelog_leads_with_the_current_version(self):
        first = re.search(r"^## (\S+)", read("CHANGELOG.md"), re.M).group(1)
        self.assertEqual(first, refusectomy.__version__)

    def test_python_floor_is_stated_once_and_consistently(self):
        floor = re.search(r'requires-python\s*=\s*">=(\d+\.\d+)"', read("pyproject.toml")).group(1)
        self.assertIn(f"Python {floor} or newer", read("README.md"))


if __name__ == "__main__":
    unittest.main()
