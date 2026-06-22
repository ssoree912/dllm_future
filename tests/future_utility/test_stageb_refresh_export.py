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
        ["sh", str(SCRIPT), "--eval", str(eval_path), "--scheduler", str(scheduler_path), "--ledger", str(ledger_path), "--out-dir", str(out_dir)],
        check=False,
        capture_output=True,
        text=True,
    )


def export_paths(tmp_dir: str) -> tuple[Path, Path, Path, Path]:
    root = Path(tmp_dir)
    return root / "eval.json", root / "scheduler.json", root / "ledger.json", root / "paper"


class StageBRefreshExportTests(unittest.TestCase):
    def test_export_paper_json_populates_real_eval_schema(self) -> None:
        # Given: populated Stage-B eval/scheduler JSON using the current eval-refresh schema.
        with tempfile.TemporaryDirectory() as tmp_dir:
            eval_path, scheduler_path, ledger_path, out_dir = export_paths(tmp_dir)
            eval_path.write_text(
                json.dumps(
                    {
                        "stage": "B",
                        "E1_correlation": {"Spearman": 0.058423757553100586, "Kendall": 0.11429442243218531, "NDCG@B": 0.2950693442619634, "recall@B": 0.25, "regret@B": 4.948204040527344, "cost_budget_fields": {"max_refresh_per_step": 12, "decision_count": 6}},
                        "E2_scheduling": {
                            "policy": "online-proxy",
                            "scheduler_delta_nll": 4.11309814453125,
                            "scheduler_accuracy": 1.0,
                            "scheduler_throughput": 0.0,
                            "policy_metrics": {"candidate_refresh_total": 24.0, "negative_reuse_count": 0.0},
                            "cost_budget_fields": {"finite_teacher_replay_count": 192},
                        },
                        "E3_student": {"decision_cost_fraction_of_saved_refresh_compute": 0.0022222920961212367, "train_loss": 0.0},
                        "E4_ablation": {"signed_teacher_count": 96},
                        "E5_harmful_refresh": {
                            "negative_refresh_count": 20,
                            "negative_refresh_frequency": 0.20833333333333334,
                            "negative_refresh_distribution": {"count": 20, "mean": -0.1721549928188324},
                            "preserving_negative_refresh_quality_delta_nll": -3.4430999755859375,
                            "preserving_negative_refresh_speed_impact": 0.0,
                            "quality_speed_impact_of_preserving_negative_refresh_tokens": {"candidate_refresh_total": 24.0, "reused_negative_count": 0.0},
                            "slices_by_age": {"0-1": 4, "2-4": 10, "5+": 6},
                            "slices_by_layer": {"0": 10, "1": 10},
                        },
                    }
                ),
                encoding="utf-8",
            )
            scheduler_path.write_text(
                json.dumps(
                    {
                        "stage": "B",
                        "policy": "online-proxy",
                        "max_refresh_per_step": 12,
                        "decision_count": 6,
                        "policy_metrics": {"candidate_budget_per_step": 4, "candidate_refresh_total": 24},
                        "steps": [
                            {"sample_id": "sample-000000", "decision_step": 1, "candidate_refresh_count": 4, "selected_candidate_positions": [27, 24, 21, 26], "reused_negative_positions": [], "total_refresh_count": 12}
                        ],
                    }
                ),
                encoding="utf-8",
            )
            ledger_path.write_text(
                json.dumps({"entries": [{"name": "Fast-dLLM", "status": "external_repo_target"}]}),
                encoding="utf-8",
            )

            # When: the export script converts current real-schema inputs.
            result = run_export(eval_path, scheduler_path, ledger_path, out_dir)

            # Then: populated paper artifacts are exported as available.
            self.assertEqual(result.returncode, 0, result.stderr)
            stdout = json.loads(result.stdout)
            self.assertEqual(stdout["status"], "exported")
            self.assertEqual(stdout["missing"], [])
            correlation = json.loads((out_dir / "correlation_table.json").read_text(encoding="utf-8"))
            scheduling = json.loads((out_dir / "scheduling_frontier.json").read_text(encoding="utf-8"))
            cost = json.loads((out_dir / "cost_budget.json").read_text(encoding="utf-8"))
            negative = json.loads((out_dir / "negative_refresh_slices.json").read_text(encoding="utf-8"))
            baseline = json.loads((out_dir / "baseline_status.json").read_text(encoding="utf-8"))
        self.assertEqual(correlation["status"], "available")
        self.assertEqual(correlation["rows"][0]["spearman"], 0.058423757553100586)
        self.assertEqual(scheduling["status"], "available")
        self.assertEqual(scheduling["summary"]["delta_nll"], 4.11309814453125)
        self.assertEqual(cost["status"], "available")
        self.assertEqual(negative["status"], "available")
        self.assertEqual(negative["summary"]["frequency"], 0.20833333333333334)
        self.assertEqual(baseline["status"], "available")

    def test_export_paper_json_marks_missing_metric_sections_unavailable(self) -> None:
        # Given: valid JSON inputs that lack populated paper metric sections.
        with tempfile.TemporaryDirectory() as tmp_dir:
            eval_path, scheduler_path, ledger_path, out_dir = export_paths(tmp_dir)
            eval_path.write_text(json.dumps({"stage": "B"}), encoding="utf-8")
            scheduler_path.write_text(json.dumps({"stage": "B", "policy": "oracle-t"}), encoding="utf-8")
            ledger_path.write_text(json.dumps({"entries": []}), encoding="utf-8")

            # When: the export script converts the sparse inputs.
            result = run_export(eval_path, scheduler_path, ledger_path, out_dir)

            # Then: success output and artifacts expose missing input status explicitly.
            self.assertEqual(result.returncode, 0, result.stderr)
            stdout = json.loads(result.stdout)
            self.assertEqual(stdout["status"], "exported_with_unavailable")
            correlation = json.loads((out_dir / "correlation_table.json").read_text(encoding="utf-8"))
            scheduling = json.loads((out_dir / "scheduling_frontier.json").read_text(encoding="utf-8"))
            cost = json.loads((out_dir / "cost_budget.json").read_text(encoding="utf-8"))
            negative = json.loads((out_dir / "negative_refresh_slices.json").read_text(encoding="utf-8"))
            baseline = json.loads((out_dir / "baseline_status.json").read_text(encoding="utf-8"))
        self.assertEqual(correlation["status"], "missing_input")
        self.assertEqual(scheduling["status"], "missing_input")
        self.assertEqual(cost["status"], "missing_input")
        self.assertEqual(negative["status"], "missing_input")
        self.assertEqual(baseline["status"], "missing_input")

    def test_export_paper_json_marks_null_metric_rows_unavailable(self) -> None:
        # Given: paper sections have placeholder rows but all required metric values are null.
        with tempfile.TemporaryDirectory() as tmp_dir:
            eval_path, scheduler_path, ledger_path, out_dir = export_paths(tmp_dir)
            eval_path.write_text(
                json.dumps(
                    {
                        "E1_correlation": {
                            "oracle_t": {
                                "spearman": None,
                                "kendall": None,
                                "ndcg_at_budget": None,
                                "recall_at_budget": None,
                            }
                        },
                        "E2_scheduling": {
                            "frontier": [{"policy": "oracle-t", "delta_nll": None}],
                            "regret_at_budget": None,
                            "delta_nll": None,
                            "throughput": None,
                        },
                        "E3_student": {"cost_budget": {"tokens_per_second": None}},
                        "E4_ablation": {"cost_budget": {}},
                        "E5_harmful_refresh": {
                            "negative_frequency": None,
                            "preserved_signed_values": None,
                            "negative_slices": [{"bucket": "negative", "frequency": None}],
                        },
                    }
                ),
                encoding="utf-8",
            )
            scheduler_path.write_text(
                json.dumps(
                    {
                        "stage": "B",
                        "policy": "oracle-t",
                        "max_refresh_per_step": 4,
                        "cost_metadata": {"tokens_per_second": None},
                    }
                ),
                encoding="utf-8",
            )
            ledger_path.write_text(
                json.dumps(
                    {
                        "entries": [
                            {
                                "name": "fast-dllm",
                                "url": None,
                                "status": None,
                                "decision": None,
                                "command": None,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            # When: the export script converts placeholder/null metric inputs.
            result = run_export(eval_path, scheduler_path, ledger_path, out_dir)

            # Then: no artifact claims availability from null or missing metric fields.
            self.assertEqual(result.returncode, 0, result.stderr)
            stdout = json.loads(result.stdout)
            self.assertEqual(stdout["status"], "exported_with_unavailable")
            for name in (
                "correlation_table.json",
                "scheduling_frontier.json",
                "cost_budget.json",
                "negative_refresh_slices.json",
                "baseline_status.json",
            ):
                payload = json.loads((out_dir / name).read_text(encoding="utf-8"))
                self.assertEqual(payload["status"], "missing_input", name)

    def test_export_paper_json_marks_structured_unavailable_metric_unavailable(self) -> None:
        # Given: evaluator-shaped E2 reports an explicit unavailable scheduler delta metric.
        with tempfile.TemporaryDirectory() as tmp_dir:
            eval_path, scheduler_path, ledger_path, out_dir = export_paths(tmp_dir)
            eval_path.write_text(
                json.dumps(
                    {
                        "E1_correlation": {
                            "Spearman": 0.5,
                            "Kendall": 0.25,
                            "NDCG@B": 0.75,
                            "recall@B": 0.6,
                            "regret@B": 1.5,
                        },
                        "E2_scheduling": {
                            "policy": "online-proxy",
                            "scheduler_delta_nll": {
                                "status": "unavailable",
                                "reason": "scheduler_selected_positions_missing",
                            },
                            "scheduler_accuracy": 1.0,
                            "scheduler_throughput": 9.0,
                            "policy_metrics": {"candidate_refresh_total": 8.0},
                            "cost_budget_fields": {"finite_teacher_replay_count": 16},
                        },
                        "E3_student": {"decision_cost_fraction_of_saved_refresh_compute": 0.2, "train_loss": 0.1},
                        "E4_ablation": {"signed_teacher_count": 4},
                        "E5_harmful_refresh": {
                            "negative_refresh_frequency": 0.1,
                            "preserving_negative_refresh_quality_delta_nll": -0.3,
                            "preserving_negative_refresh_speed_impact": 0.0,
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
            ledger_path.write_text(json.dumps({"entries": [{"name": "Fast-dLLM", "status": "ok"}]}), encoding="utf-8")

            # When: the export script converts the evaluator-shaped unavailable metric.
            result = run_export(eval_path, scheduler_path, ledger_path, out_dir)

            # Then: the structured unavailable metric prevents a false available export.
            self.assertEqual(result.returncode, 0, result.stderr)
            stdout = json.loads(result.stdout)
            self.assertEqual(stdout["status"], "exported_with_unavailable")
            self.assertEqual(stdout["missing"], ["scheduling_frontier.json"])
            scheduling = json.loads((out_dir / "scheduling_frontier.json").read_text(encoding="utf-8"))
        self.assertEqual(scheduling["status"], "missing_input")
        self.assertEqual(scheduling["summary"]["delta_nll"]["status"], "unavailable")


if __name__ == "__main__":
    unittest.main()
