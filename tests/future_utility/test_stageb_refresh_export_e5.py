from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Final


SCRIPT: Final = (
    Path(__file__).resolve().parents[2]
    / "experiments"
    / "EXP-20260622-refresh-value-scheduling"
    / "export_paper_json.sh"
)


def run_export(
    eval_path: Path,
    scheduler_path: Path,
    ledger_path: Path,
    out_dir: Path,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            "sh",
            str(SCRIPT),
            "--eval",
            str(eval_path),
            "--scheduler",
            str(scheduler_path),
            "--ledger",
            str(ledger_path),
            "--out-dir",
            str(out_dir),
        ],
        check=False,
        capture_output=True,
        text=True,
    )


class StageBRefreshExportE5Tests(unittest.TestCase):
    def test_real_schema_unavailable_slice_counts_do_not_make_e5_available(self) -> None:
        # Given: real-schema E5 slice labels with only null or structured-unavailable counts.
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            eval_path = root / "eval.json"
            scheduler_path = root / "scheduler.json"
            ledger_path = root / "ledger.json"
            out_dir = root / "paper"
            unavailable_count = {
                "status": "unavailable",
                "reason": "negative_refresh_slice_count_missing",
            }
            eval_path.write_text(
                json.dumps(
                    {
                        "E1_correlation": {
                            "Spearman": 0.5,
                            "Kendall": 0.25,
                            "NDCG@B": 0.75,
                            "recall@B": 0.6,
                            "regret@B": 1.5,
                            "cost_budget_fields": {"max_refresh_per_step": 4},
                        },
                        "E2_scheduling": {
                            "policy": "online-proxy",
                            "scheduler_delta_nll": 0.2,
                            "scheduler_throughput": 8.0,
                            "cost_budget_fields": {"finite_teacher_replay_count": 16},
                        },
                        "E3_student": {
                            "decision_cost_fraction_of_saved_refresh_compute": 0.2,
                            "train_loss": 0.1,
                        },
                        "E4_ablation": {"signed_teacher_count": 4},
                        "E5_harmful_refresh": {
                            "negative_refresh_frequency": None,
                            "preserving_negative_refresh_quality_delta_nll": None,
                            "preserving_negative_refresh_speed_impact": None,
                            "slices_by_age": {"0-1": unavailable_count},
                            "slices_by_layer": {"0": None},
                            "slices_by_token_type": {"prompt": unavailable_count},
                        },
                    }
                ),
                encoding="utf-8",
            )
            scheduler_path.write_text(
                json.dumps(
                    {
                        "policy": "online-proxy",
                        "max_refresh_per_step": 4,
                        "policy_metrics": {"candidate_refresh_total": 8.0},
                    }
                ),
                encoding="utf-8",
            )
            ledger_path.write_text(
                json.dumps({"entries": [{"name": "Fast-dLLM", "status": "ok"}]}),
                encoding="utf-8",
            )

            # When: the exporter normalizes current real-schema slices_by_* rows.
            result = run_export(eval_path, scheduler_path, ledger_path, out_dir)

            # Then: slice labels alone do not make the E5 artifact available.
            self.assertEqual(result.returncode, 0, result.stderr)
            stdout = json.loads(result.stdout)
            negative = json.loads(
                (out_dir / "negative_refresh_slices.json").read_text(encoding="utf-8")
            )
        self.assertEqual(stdout["status"], "exported_with_unavailable")
        self.assertIn("negative_refresh_slices.json", stdout["missing"])
        self.assertEqual(negative["status"], "missing_input")


if __name__ == "__main__":
    unittest.main()
