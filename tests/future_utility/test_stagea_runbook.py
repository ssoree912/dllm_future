from __future__ import annotations

import re
import subprocess
import sys
import unittest
from pathlib import Path

from future_utility.stagea_cli_parser import build_stagea_parser


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = PROJECT_ROOT / "experiments" / "EXP-20260620-blockwise-future-utility"
FORBIDDEN_STAGE_A_CLAIMS = re.compile(
    r"TPS|throughput|peak allocated|peak_allocated_gpu_memory|latency improvement"
)


class StageARunbookTests(unittest.TestCase):
    def test_smoke_dry_run_lists_existing_stagea_commands_without_execution(self) -> None:
        # Given: the Stage-A smoke runbook script and the real Stage-A CLI parser.
        parser = build_stagea_parser()
        script_path = EXPERIMENT_DIR / "run_smoke.sh"
        expected_commands = (
            "collect-trace",
            "label",
            "eval-signals",
            "build-student-features",
            "train-student",
            "eval-student",
        )

        # When: the runbook is asked for a dry-run command plan.
        result = subprocess.run(
            ["sh", str(script_path), "--dry-run"],
            cwd=PROJECT_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )

        # Then: every advertised command is a real CLI subcommand and nothing executes.
        self.assertEqual(result.returncode, 0, result.stderr)
        for command in expected_commands:
            with self.subTest(command=command):
                self.assertIn(command, parser._subparsers._group_actions[0].choices)
                self.assertIn(command, result.stdout)
        self.assertIn("DRY_RUN=1", result.stdout)
        self.assertIn("--teacher gradient", result.stdout)
        self.assertIn("--teacher loo", result.stdout)
        self.assertIn("--source synthetic-smoke", result.stdout)
        self.assertIn("student-features/future-attention", result.stdout)
        self.assertNotIn("written", result.stdout)

    def test_unknown_smoke_argument_is_rejected(self) -> None:
        # Given: the Stage-A smoke script CLI boundary.
        script_path = EXPERIMENT_DIR / "run_smoke.sh"

        # When: an unsupported argument is supplied.
        result = subprocess.run(
            ["sh", str(script_path), "--unknown-option"],
            cwd=PROJECT_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )

        # Then: the script fails fast instead of guessing.
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("unknown argument", result.stderr)

    def test_runbook_documents_gates_and_legacy_boundary_without_forbidden_claims(self) -> None:
        # Given: the experiment index and new runbook files.
        paths = (
            PROJECT_ROOT / "experiments" / "README.md",
            EXPERIMENT_DIR / "README.md",
            EXPERIMENT_DIR / "templates" / "gate-report.md",
        )

        # When: their text is scanned.
        combined = "\n".join(path.read_text(encoding="utf-8") for path in paths)

        # Then: the required gates and legacy separation are explicit, and forbidden Stage-A claims are absent.
        for gate in ("Gate 0", "Gate 1", "Gate 2", "Gate 3", "Gate 4"):
            with self.subTest(gate=gate):
                self.assertIn(gate, combined)
        self.assertIn("legacy", combined.lower())
        self.assertIn("not evidence for Stage-A", combined)
        self.assertIsNone(FORBIDDEN_STAGE_A_CLAIMS.search(combined))


if __name__ == "__main__":
    unittest.main()
