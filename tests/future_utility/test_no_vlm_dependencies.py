from __future__ import annotations

import unittest
from pathlib import Path


class FutureUtilityDependencyTests(unittest.TestCase):
    def test_future_utility_package_has_no_vlm_or_cnn_dependencies(self) -> None:
        # Given: the future utility source and tests.
        root = Path(__file__).resolve().parents[2]
        search_roots = [root / "src" / "future_utility"]
        banned_terms = ("llava", "vision", "image", "cnn", "conv")

        # When: package text is scanned for copied VLM/CNN assumptions.
        self.assertTrue(search_roots[0].exists(), "future_utility source package is missing")
        matches: list[str] = []
        for search_root in search_roots:
            if not search_root.exists():
                continue
            for path in search_root.rglob("*.py"):
                haystack = path.read_text().lower()
                for term in banned_terms:
                    if term in haystack:
                        matches.append(f"{path.relative_to(root)}:{term}")

        # Then: no future-utility module depends on VLM-specific vocabulary.
        self.assertEqual(matches, [])


if __name__ == "__main__":
    unittest.main()
