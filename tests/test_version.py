"""Guard against version drift between the places that hard-code it.

The release version is repeated in packaging metadata, the detector package,
the backend, and the frontend fallback shown before ``/api/meta`` answers.
``shelf_detector.__version__`` once lagged a release behind (0.2.0 while
everything else said 0.3.0), so ``--version`` and ``/api/meta`` reported a
stale version. This test pins every copy to ``pyproject.toml``.
"""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

from shelf_detector import __version__

REPO_ROOT = Path(__file__).resolve().parents[1]


def _search(relative_path: str, pattern: str) -> str:
    text = (REPO_ROOT / relative_path).read_text(encoding="utf-8-sig")
    match = re.search(pattern, text, flags=re.MULTILINE)
    if match is None:
        raise AssertionError(f"no version found in {relative_path} ({pattern!r})")
    return match.group(1)


class VersionConsistencyTest(unittest.TestCase):
    def test_all_version_copies_match_pyproject(self) -> None:
        expected = _search("pyproject.toml", r'^version = "([^"]+)"$')
        copies = {
            "shelf_detector.__version__": __version__,
            "backend/__init__.py": _search(
                "backend/__init__.py", r'^__version__ = "([^"]+)"$'
            ),
            "backend/main.py SERVICE_VERSION": _search(
                "backend/main.py", r'^SERVICE_VERSION = "([^"]+)"$'
            ),
            "frontend/package.json": json.loads(
                (REPO_ROOT / "frontend/package.json").read_text(encoding="utf-8")
            )["version"],
            "frontend/src/App.vue fallback": _search(
                "frontend/src/App.vue", r"const version = ref\('([^']+)'\)"
            ),
            "CHANGELOG.md latest heading": _search(
                "CHANGELOG.md", r"^## (\S+)$"
            ),
        }
        for where, found in copies.items():
            with self.subTest(where=where):
                self.assertEqual(found, expected)


if __name__ == "__main__":
    unittest.main()
