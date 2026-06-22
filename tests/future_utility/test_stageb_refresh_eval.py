from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from tests.future_utility.test_stageb_refresh_records import _stageb_artifact


class StageBRefreshEvalTests(unittest.TestCase):
    def test_kendall_uses_bounded_sample_for_large_vectors(self) -> None:
        # Given: a vector larger than the exact Kendall pairwise budget.
        from future_utility.stageb_refresh_eval_metrics import MAX_EXACT_KENDALL_ITEMS, kendall

        left = torch.arange(MAX_EXACT_KENDALL_ITEMS + 10, dtype=torch.float32)
        right = left.clone()

        # When: Kendall correlation is computed for the large vector.
        score = kendall(left, right)

        # Then: the deterministic bounded sample preserves the perfect ranking signal.
        self.assertEqual(score, 1.0)

    def test_report_contains_e1_to_e5_signed_sections(self) -> None:
        # Given: signed teacher, proxy, trace, and scheduler artifacts.
        from future_utility.stageb_refresh_eval import evaluate_stageb_refresh
        from future_utility.stageb_refresh_records import save_stageb_refresh_artifact

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            trace = root / "trace"
            finite = root / "task-4-labels"
            proxy = root / "task-6-labels"
            trace.mkdir()
            finite.mkdir()
            proxy.mkdir()
            save_stageb_refresh_artifact(_stageb_artifact(), trace / "record.pt")
            save_stageb_refresh_artifact(_stageb_artifact(), finite / "record.pt")
            save_stageb_refresh_artifact(
                replace(
                    _stageb_artifact(),
                    refresh_value_source="online_refresh_proxy",
                    utility_raw=torch.tensor([[0.1, 1.2], [0.5, 0.2]], dtype=torch.float32),
                    raw_metadata={"primary_value_semantics": "online_deployable_proxy_score"},
                ),
                proxy / "record.pt",
            )
            scheduler = root / "scheduler.json"
            scheduler.write_text(
                json.dumps(
                    {
                        "stage": "B",
                        "policy": "online-proxy",
                        "max_refresh_per_step": 1,
                        "decision_count": 1,
                        "policy_metrics": {
                            "negative_reuse_count": 2,
                            "candidate_refresh_total": 1,
                        },
                    }
                ),
                encoding="utf-8",
            )

            # When: the public evaluator builds a report.
            report = evaluate_stageb_refresh(trace, root, scheduler)

        # Then: every required section and signed-value metric is present.
        self.assertEqual(report["stage"], "B")
        for key in (
            "E1_correlation",
            "E2_scheduling",
            "E3_student",
            "E4_ablation",
            "E5_harmful_refresh",
        ):
            self.assertIn(key, report)
        self.assertIn("Spearman", report["E1_correlation"])
        self.assertIn("Kendall", report["E1_correlation"])
        self.assertIn("NDCG@B", report["E1_correlation"])
        self.assertIn("signed_calibration", report["E1_correlation"])
        self.assertGreater(report["E5_harmful_refresh"]["negative_refresh_count"], 0)
        self.assertFalse(report["E5_harmful_refresh"]["signed_values_collapsed_to_abs_risk"])

    def test_discovers_final_qa_finite_and_proxy_label_directories(self) -> None:
        # Given: final manual QA writes finite and proxy labels under sibling directories.
        from future_utility.stageb_refresh_eval import evaluate_stageb_refresh
        from future_utility.stageb_refresh_records import save_stageb_refresh_artifact

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            trace = root / "trace"
            finite = root / "finite"
            proxy = root / "proxy"
            trace.mkdir()
            finite.mkdir()
            proxy.mkdir()
            save_stageb_refresh_artifact(_stageb_artifact(), trace / "record.pt")
            save_stageb_refresh_artifact(_stageb_artifact(), finite / "record.pt")
            save_stageb_refresh_artifact(
                replace(
                    _stageb_artifact(),
                    refresh_value_source="online_refresh_proxy",
                    utility_raw=torch.tensor([[0.1, 1.2], [0.5, 0.2]], dtype=torch.float32),
                    raw_metadata={"primary_value_semantics": "online_deployable_proxy_score"},
                ),
                proxy / "record.pt",
            )
            scheduler = root / "scheduler.json"
            scheduler.write_text(
                json.dumps({"stage": "B", "policy": "online-proxy", "policy_metrics": {}}),
                encoding="utf-8",
            )

            # When: eval receives the parent labels root used by final QA.
            report = evaluate_stageb_refresh(trace, root, scheduler)

        # Then: finite teacher and proxy labels are discovered by source marker.
        self.assertEqual(report["stage"], "B")
        self.assertIn("E1_correlation", report)
        self.assertIn("E5_harmful_refresh", report)
        self.assertGreater(report["E5_harmful_refresh"]["negative_refresh_count"], 0)

    def test_rejects_missing_e5_refresh_report(self) -> None:
        # Given: a report payload without harmful-refresh analysis.
        from future_utility.records import RecordSchemaError
        from future_utility.stageb_refresh_eval import validate_stageb_refresh_eval_report

        report = {
            "stage": "B",
            "E1_correlation": {},
            "E2_scheduling": {},
            "E3_student": {},
            "E4_ablation": {},
        }

        # When / Then: report validation fails closed instead of emitting an incomplete eval.
        with self.assertRaises(RecordSchemaError) as error:
            validate_stageb_refresh_eval_report(report)
        self.assertIn("E5_harmful_refresh", str(error.exception))

    def test_rejects_unsigned_positive_only_refresh_report(self) -> None:
        # Given: a finite-teacher label that is unsigned and has only positive observed values.
        from future_utility.records import RecordSchemaError
        from future_utility.stageb_refresh_eval import evaluate_stageb_refresh
        from future_utility.stageb_refresh_records import save_stageb_refresh_artifact

        positive_only = replace(
            _stageb_artifact(),
            utility_raw=torch.tensor([[0.75, 1.25], [0.5, 0.25]], dtype=torch.float32),
            raw_metadata={"teacher": "dense_oracle", "signed": False},
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            trace = root / "trace"
            finite = root / "task-4-labels"
            trace.mkdir()
            finite.mkdir()
            save_stageb_refresh_artifact(_stageb_artifact(), trace / "record.pt")
            save_stageb_refresh_artifact(positive_only, finite / "record.pt")
            scheduler = root / "scheduler.json"
            scheduler.write_text(
                json.dumps({"stage": "B", "policy": "online-proxy", "policy_metrics": {}}),
                encoding="utf-8",
            )

            # When / Then: evaluation rejects the unsigned positive-only teacher.
            with self.assertRaises(RecordSchemaError) as error:
                evaluate_stageb_refresh(trace, root, scheduler)
        self.assertIn("signed finite teacher", str(error.exception))

    def test_e2_scheduler_delta_uses_scheduled_positions_only(self) -> None:
        # Given: finite teacher labels have positive values outside the scheduler selection.
        from future_utility.stageb_refresh_eval import evaluate_stageb_refresh
        from future_utility.stageb_refresh_records import save_stageb_refresh_artifact

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            trace = root / "trace"
            finite = root / "task-4-labels"
            trace.mkdir()
            finite.mkdir()
            save_stageb_refresh_artifact(_stageb_artifact(), trace / "record.pt")
            save_stageb_refresh_artifact(_stageb_artifact(), finite / "record.pt")
            scheduler = root / "scheduler.json"
            scheduler.write_text(
                json.dumps(
                    {
                        "stage": "B",
                        "policy": "oracle-t",
                        "policy_metrics": {},
                        "steps": [
                            {
                                "sample_id": "gsm8k-train-000001",
                                "decision_step": 3,
                                "selected_candidate_positions": [6],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            # When: E2 scheduling metrics are computed from the scheduler artifact.
            report = evaluate_stageb_refresh(trace, root, scheduler)

        # Then: delta-NLL sums only positive teacher values at scheduled positions.
        e2 = report["E2_scheduling"]
        self.assertIsInstance(e2, dict)
        self.assertEqual(e2["scheduler_delta_nll"], 1.25)

    def test_e2_scheduler_delta_is_structured_unavailable_without_steps(self) -> None:
        # Given: a scheduler payload does not include selected positions.
        from future_utility.stageb_refresh_eval_metrics import e2_scheduling
        from future_utility.stageb_refresh_eval_types import StageBRefreshEvalInputs

        inputs = StageBRefreshEvalInputs(
            trace_records=(),
            finite_labels=(),
            gradient_labels=(),
            proxy_labels=(),
            scheduler_payload={"stage": "B", "policy": "oracle-t", "policy_metrics": {}},
            student_metrics={},
        )

        # When: E2 scheduling metrics are computed.
        e2 = e2_scheduling(torch.tensor([1.0, 2.0]), inputs)

        # Then: the unavailable delta is explicit rather than a misleading all-positive sum.
        self.assertEqual(
            e2["scheduler_delta_nll"],
            {"status": "unavailable", "reason": "scheduler_selected_positions_missing"},
        )

    def test_cli_eval_refresh_writes_json(self) -> None:
        # Given: a minimal Stage-B eval input tree.
        from future_utility.stageb_refresh_records import save_stageb_refresh_artifact

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            trace = root / "trace"
            finite = root / "task-4-labels"
            trace.mkdir()
            finite.mkdir()
            save_stageb_refresh_artifact(_stageb_artifact(), trace / "record.pt")
            save_stageb_refresh_artifact(_stageb_artifact(), finite / "record.pt")
            scheduler = root / "scheduler.json"
            out = root / "eval.json"
            scheduler.write_text(
                json.dumps({"stage": "B", "policy": "online-proxy", "policy_metrics": {}}),
                encoding="utf-8",
            )

            # When: the CLI runs the eval-refresh command.
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "future_utility.stageb_cli",
                    "eval-refresh",
                    "--trace",
                    str(trace),
                    "--labels-root",
                    str(root),
                    "--scheduler",
                    str(scheduler),
                    "--out",
                    str(out),
                ],
                check=False,
                capture_output=True,
                text=True,
            )

            # Then: the output JSON contains the required Stage-B eval surface.
            self.assertEqual(result.returncode, 0, result.stderr)
            payload = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(payload["stage"], "B")
            self.assertIn("E5_harmful_refresh", payload)


if __name__ == "__main__":
    unittest.main()
