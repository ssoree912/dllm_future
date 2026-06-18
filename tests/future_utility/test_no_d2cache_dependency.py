from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path


class D2CacheDependencyTests(unittest.TestCase):
    def test_cache_package_does_not_export_d2cache_algorithm(self) -> None:
        # Given: the cache package is imported for base cache execution types.
        repo = Path(__file__).resolve().parents[2]

        # When: src.cache is imported in a fresh process.
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import src.cache; print(hasattr(src.cache, 'd2Cache'))",
            ],
            cwd=repo,
            check=False,
            capture_output=True,
            text=True,
        )

        # Then: the removed d2Cache algorithm is not part of this checkout's cache API.
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "False")

    def test_d2cache_source_and_config_are_removed(self) -> None:
        # Given: d2Cache is maintained in the separate baseline checkout.
        repo = Path(__file__).resolve().parents[2]

        # When: this future-utility checkout is inspected.
        source_path = repo / "src" / "cache" / "d2cache.py"
        config_path = repo / "configs" / "cache" / "d2cache.yaml"

        # Then: local d2Cache implementation and Hydra preset are absent.
        self.assertFalse(source_path.exists())
        self.assertFalse(config_path.exists())

    def test_llada_model_has_no_d2cache_specific_attention_branch(self) -> None:
        # Given: future-utility oracle capture passes output_attentions explicitly.
        model_path = Path(__file__).resolve().parents[2] / "src" / "models" / "llada" / "modeling_llada.py"

        # When: the LLaDA model source is inspected.
        source = model_path.read_text(encoding="utf-8")

        # Then: it does not depend on the d2Cache class to force attention weights.
        self.assertNotIn("d2Cache", source)
        self.assertNotIn("isinstance(past_key_values, d2Cache)", source)


if __name__ == "__main__":
    unittest.main()
