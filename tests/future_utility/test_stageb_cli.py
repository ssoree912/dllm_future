from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests.future_utility.test_stageb_refresh_records import _stageb_artifact


class StageBCliTests(unittest.TestCase):
    def test_inspect_record_reports_signed_refresh_summary(self) -> None:
        # Given: a valid Stage-B refresh artifact on disk.
        from future_utility.stageb_refresh_records import save_stageb_refresh_artifact

        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "stageb-refresh.pt"
            save_stageb_refresh_artifact(_stageb_artifact(), path)

            # When: the public CLI inspects the record.
            result = subprocess.run(
                [sys.executable, "-m", "future_utility.stageb_cli", "inspect-record", str(path)],
                check=False,
                capture_output=True,
                text=True,
            )

        # Then: JSON exposes the Stage-B identity and signed utility bounds.
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["stage"], "B")
        self.assertEqual(payload["schema_version"], 1)
        self.assertLess(payload["signed_utility_min"], 0.0)
        self.assertGreater(payload["signed_utility_max"], 0.0)
        self.assertEqual(payload["candidate_count"], 2)
        self.assertEqual(payload["active_query_count"], 2)


if __name__ == "__main__":
    unittest.main()
