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


class StageBRefreshSchedulerTests(unittest.TestCase):
    def test_top_b_period_and_negative_values_follow_refresh_contract(self) -> None:
        # Given: signed refresh values include positive and harmful refresh candidates.
        from future_utility.stageb_refresh_scheduler import (
            StageBRefreshSchedulerConfig,
            run_refresh_scheduler,
        )

        artifact = _stageb_artifact()

        # When: top-B scheduling runs without a full-refresh boundary.
        report = run_refresh_scheduler(
            (artifact,),
            StageBRefreshSchedulerConfig(policy="oracle-t", budget=1, threshold=0.0, period=8),
        )

        # Then: candidates stay within budget, active queries are forced fresh, and negative values are reused.
        self.assertEqual(report.stage, "B")
        self.assertEqual(report.policy, "oracle-t")
        self.assertLessEqual(report.max_candidate_refresh_per_step, 1)
        self.assertEqual(report.max_total_refresh_per_step, 3)
        self.assertEqual(report.steps[0].active_query_positions, (3, 4))
        self.assertEqual(report.steps[0].candidate_refresh_count, 1)
        self.assertEqual(report.steps[0].reused_negative_positions, (2,))
        self.assertEqual(report.steps[0].cache_age_after[0][1], 0)

        # Given: the decision lands on the full-refresh period boundary.
        period_artifact = replace(artifact, decision_step=8)

        # When: the same scheduler sees the period boundary.
        period_report = run_refresh_scheduler(
            (period_artifact,),
            StageBRefreshSchedulerConfig(policy="oracle-t", budget=1, threshold=0.0, period=8),
        )

        # Then: full refresh resets every candidate age even when top-B budget is smaller.
        self.assertTrue(period_report.steps[0].full_refresh)
        self.assertEqual(period_report.steps[0].candidate_refresh_count, 2)
        self.assertEqual(period_report.steps[0].cache_age_after, ((0, 0), (0, 0)))

    def test_full_refresh_reports_candidate_budget_and_total_refresh_separately(self) -> None:
        # Given: a full-refresh boundary where actual refreshed positions exceed the candidate budget.
        from future_utility.stageb_refresh_scheduler import (
            StageBRefreshSchedulerConfig,
            run_refresh_scheduler,
        )

        artifact = replace(_stageb_artifact(), decision_step=8)

        # When: the scheduler intentionally refreshes every candidate on the period boundary.
        report = run_refresh_scheduler(
            (artifact,),
            StageBRefreshSchedulerConfig(policy="oracle-t", budget=1, threshold=0.0, period=8),
        )

        # Then: budgeted candidate refresh and actual total refresh are not conflated.
        self.assertEqual(report.max_candidate_refresh_per_step, 2)
        self.assertEqual(report.max_budgeted_candidate_refresh_per_step, 1)
        self.assertEqual(report.max_total_refresh_per_step, 4)
        self.assertEqual(report.max_refresh_per_step, 4)
        self.assertEqual(report.policy_metrics["candidate_budget_per_step"], 1)
        self.assertEqual(report.policy_metrics["budgeted_candidate_refresh_total"], 1)
        self.assertEqual(report.policy_metrics["actual_candidate_refresh_total"], 2)
        self.assertEqual(report.policy_metrics["full_refresh_candidate_refresh_total"], 2)
        self.assertEqual(report.policy_metrics["total_refresh_total"], 4)
        self.assertEqual(report.steps[0].top_b_refresh_count, 1)
        self.assertEqual(report.steps[0].candidate_refresh_count, 2)
        self.assertEqual(report.steps[0].total_refresh_count, 4)

    def test_measured_proxy_preserves_signed_values_for_selection_and_reuse(self) -> None:
        # Given: normalized measured-proxy scores have a harmful negative candidate with large magnitude.
        from future_utility.stageb_refresh_scheduler import (
            StageBRefreshSchedulerConfig,
            run_refresh_scheduler,
        )

        artifact = _stageb_artifact()

        # When: measured-proxy scheduling ranks candidates.
        report = run_refresh_scheduler(
            (artifact,),
            StageBRefreshSchedulerConfig(policy="measured-proxy", budget=2, threshold=0.0, period=8),
        )

        # Then: the negative signed value is preserved for reuse instead of winning by absolute magnitude.
        self.assertEqual(report.steps[0].selected_candidate_positions, (6,))
        self.assertEqual(report.steps[0].reused_negative_positions, (2,))
        self.assertEqual(report.steps[0].candidate_refresh_count, 1)

    def test_active_queries_are_forced_fresh_when_base_refresh_set_is_empty(self) -> None:
        # Given: an otherwise valid scheduler artifact carries no base refresh positions.
        from future_utility.stageb_refresh_scheduler import (
            StageBRefreshSchedulerConfig,
            run_refresh_scheduler,
        )

        artifact = replace(_stageb_artifact(), base_refresh_set=())

        # When: the scheduler evaluates a candidate policy.
        report = run_refresh_scheduler(
            (artifact,),
            StageBRefreshSchedulerConfig(policy="oracle-t", budget=1, threshold=0.0, period=8),
        )

        # Then: active queries are explicitly present in the forced refresh set.
        self.assertEqual(report.steps[0].base_refresh_positions, ())
        self.assertEqual(report.steps[0].forced_refresh_positions, (3, 4))
        self.assertTrue(report.policy_metrics["active_query_always_fresh"])

    def test_negative_scores_are_reused_even_when_threshold_is_negative(self) -> None:
        # Given: a negative threshold would otherwise make harmful refresh values eligible.
        from future_utility.stageb_refresh_scheduler import (
            StageBRefreshSchedulerConfig,
            run_refresh_scheduler,
        )

        artifact = _stageb_artifact()

        # When: top-B scheduling runs with a threshold below zero.
        report = run_refresh_scheduler(
            (artifact,),
            StageBRefreshSchedulerConfig(policy="oracle-t", budget=2, threshold=-1.0, period=8),
        )

        # Then: only positive signed predictions are selected and negative predictions remain reused.
        self.assertEqual(report.steps[0].selected_candidate_positions, (6,))
        self.assertEqual(report.steps[0].reused_negative_positions, (2,))
        self.assertEqual(report.steps[0].candidate_refresh_count, 1)

    def test_synthetic_metrics_cover_scheduler_and_baseline_policy_names(self) -> None:
        # Given: synthetic Stage-B records from local policy states.
        from future_utility.stageb_refresh_scheduler import (
            StageBRefreshSchedulerConfig,
            run_refresh_scheduler,
        )

        records = (_stageb_artifact(),)
        policies = (
            "dense",
            "random",
            "periodic",
            "online-proxy",
            "dllm-cache-local",
            "d2cache-local",
        )

        # When: each policy is evaluated through the public scheduler function.
        reports = {
            policy: run_refresh_scheduler(
                records,
                StageBRefreshSchedulerConfig(policy=policy, budget=2, threshold=0.0, period=8),
            )
            for policy in policies
        }

        # Then: reports expose Stage-B synthetic metrics for every required local policy family.
        self.assertEqual(sorted(reports), sorted(policies))
        for policy, report in reports.items():
            self.assertEqual(report.stage, "B")
            self.assertEqual(report.policy, policy)
            self.assertIn(policy, report.policy_metrics)
            self.assertLessEqual(report.max_candidate_refresh_per_step, 2)
            self.assertLessEqual(report.max_total_refresh_per_step, 4)

    def test_student_policy_loads_checkpoint_for_scores(self) -> None:
        # Given: a toy checkpoint whose model scores prefer candidate 2 and reject candidate 6.
        from future_utility.stageb_refresh_records import save_stageb_refresh_artifact
        from future_utility.stageb_refresh_scheduler import (
            StageBRefreshSchedulerConfig,
            run_refresh_scheduler,
        )
        from future_utility.stageb_refresh_student import (
            DEFAULT_FEATURE_DIM,
            StageBRefreshStudentScorer,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            checkpoint = root / "student"
            trace = root / "trace"
            trace.mkdir()
            scorer = StageBRefreshStudentScorer(feature_dim=DEFAULT_FEATURE_DIM, layer_indices=(0, 1))
            with torch.no_grad():
                first = scorer.network[0]
                second = scorer.network[2]
                first.weight.zero_()
                first.bias.zero_()
                first.weight[0, 4] = -1.0
                first.bias[0] = 0.25
                second.weight.zero_()
                second.bias.zero_()
                second.weight[0, 0] = 1.0
            scorer.save_pretrained(checkpoint, {"stage": "B"})
            artifact = _stageb_artifact()
            save_stageb_refresh_artifact(artifact, trace / "record.pt")

            # When: student scheduling runs through the public checkpoint-backed policy.
            report = run_refresh_scheduler(
                (artifact,),
                StageBRefreshSchedulerConfig(
                    policy="student",
                    budget=2,
                    threshold=0.0,
                    period=8,
                    student_checkpoint=checkpoint,
                ),
            )
            cli_out = root / "scheduler.json"
            cli = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "future_utility.stageb_cli",
                    "run-scheduler",
                    "--trace",
                    str(trace),
                    "--policy",
                    "student",
                    "--budget",
                    "2",
                    "--period",
                    "8",
                    "--student-checkpoint",
                    str(checkpoint),
                    "--out",
                    str(cli_out),
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            cli_payload = json.loads(cli_out.read_text(encoding="utf-8"))

        # Then: model scores drive selection, negative predictions are reused, and active queries stay fresh.
        self.assertEqual(report.steps[0].selected_candidate_positions, (2,))
        self.assertEqual(report.steps[0].reused_negative_positions, (6,))
        self.assertEqual(report.steps[0].forced_refresh_positions, (3, 4))
        self.assertTrue(report.policy_metrics["active_query_always_fresh"])
        self.assertEqual(cli.returncode, 0, cli.stderr)
        self.assertEqual(cli_payload["steps"][0]["selected_candidate_positions"], [2])
        self.assertEqual(cli_payload["steps"][0]["reused_negative_positions"], [6])

    def test_two_student_policy_refreshes_only_retained_candidates(self) -> None:
        # Given: toy retention scorer that prefers candidate at position 2 over position 6.
        from future_utility.stagea_retention_student import (
            DEFAULT_RETENTION_FEATURE_DIM,
            StageARetentionStudentScorer,
        )
        from future_utility.stageb_refresh_scheduler import (
            StageBRefreshSchedulerConfig,
            run_refresh_scheduler,
        )
        from future_utility.stageb_refresh_student import (
            DEFAULT_FEATURE_DIM,
            StageBRefreshStudentScorer,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            ret_ckpt = root / "retention"
            ref_ckpt = root / "refresh"

            # Retention scorer: bias the network to score position 2 (index 0) higher.
            ret_scorer = StageARetentionStudentScorer(feature_dim=DEFAULT_RETENTION_FEATURE_DIM, layer_indices=(0, 1))
            with torch.no_grad():
                ret_scorer.network[0].weight.zero_()
                ret_scorer.network[0].bias.zero_()
                ret_scorer.network[2].weight.zero_()
                ret_scorer.network[2].bias.fill_(1.0)
            ret_scorer.save_pretrained(ret_ckpt)

            # Refresh scorer: always gives positive scores so selection depends on retention.
            ref_scorer = StageBRefreshStudentScorer(feature_dim=DEFAULT_FEATURE_DIM, layer_indices=(0, 1))
            with torch.no_grad():
                ref_scorer.network[0].weight.zero_()
                ref_scorer.network[0].bias.zero_()
                ref_scorer.network[2].weight.zero_()
                ref_scorer.network[2].bias.fill_(1.0)
            ref_scorer.save_pretrained(ref_ckpt, {"stage": "B"})

            artifact = _stageb_artifact()

            # When: two-student policy with retention_ratio=0.5 keeps only 1 of 2 candidates.
            report = run_refresh_scheduler(
                (artifact,),
                StageBRefreshSchedulerConfig(
                    policy="two-student",
                    budget=2,
                    threshold=0.0,
                    period=0,
                    student_checkpoint=ref_ckpt,
                    retention_checkpoint=ret_ckpt,
                    retention_ratio=0.5,
                ),
            )

        # Then: selected refresh positions are a subset of retained candidate positions.
        step = report.steps[0]
        self.assertIsNotNone(step.retained_candidate_positions)
        self.assertIsNotNone(step.dropped_candidate_positions)
        self.assertTrue(step.refresh_subset_of_retained)
        self.assertEqual(step.aggregation_method, "layer_mean")
        selected = frozenset(step.selected_candidate_positions)
        dropped = frozenset(step.dropped_candidate_positions)
        self.assertTrue(selected.isdisjoint(dropped), "selected refresh must not include dropped candidates")
        retained = frozenset(step.retained_candidate_positions)
        self.assertTrue(selected.issubset(retained), "selected refresh must be subset of retained")

    def test_two_student_full_refresh_respects_retention_mask(self) -> None:
        # Given: toy scorers and a full-refresh boundary (period=1 → every step is full-refresh).
        from future_utility.stagea_retention_student import (
            DEFAULT_RETENTION_FEATURE_DIM,
            StageARetentionStudentScorer,
        )
        from future_utility.stageb_refresh_scheduler import (
            StageBRefreshSchedulerConfig,
            run_refresh_scheduler,
        )
        from future_utility.stageb_refresh_student import (
            DEFAULT_FEATURE_DIM,
            StageBRefreshStudentScorer,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            ret_ckpt = root / "retention"
            ref_ckpt = root / "refresh"
            ret_scorer = StageARetentionStudentScorer(feature_dim=DEFAULT_RETENTION_FEATURE_DIM, layer_indices=(0, 1))
            with torch.no_grad():
                ret_scorer.network[0].weight.zero_()
                ret_scorer.network[0].bias.zero_()
                ret_scorer.network[2].weight.zero_()
                ret_scorer.network[2].bias.fill_(1.0)
            ret_scorer.save_pretrained(ret_ckpt)
            ref_scorer = StageBRefreshStudentScorer(feature_dim=DEFAULT_FEATURE_DIM, layer_indices=(0, 1))
            with torch.no_grad():
                ref_scorer.network[0].weight.zero_()
                ref_scorer.network[0].bias.zero_()
                ref_scorer.network[2].weight.zero_()
                ref_scorer.network[2].bias.fill_(1.0)
            ref_scorer.save_pretrained(ref_ckpt, {"stage": "B"})

            artifact = _stageb_artifact()

            # When: full-refresh boundary fires (period=1 divides every decision_step).
            report = run_refresh_scheduler(
                (artifact,),
                StageBRefreshSchedulerConfig(
                    policy="two-student",
                    budget=2,
                    threshold=0.0,
                    period=1,
                    student_checkpoint=ref_ckpt,
                    retention_checkpoint=ret_ckpt,
                    retention_ratio=0.5,
                ),
            )

        # Then: full_refresh is set and dropped candidates are absent from the selected set.
        step = report.steps[0]
        self.assertTrue(step.full_refresh)
        dropped = frozenset(step.dropped_candidate_positions or ())
        selected = frozenset(step.selected_candidate_positions)
        self.assertTrue(selected.isdisjoint(dropped), "full-refresh must not refresh dropped candidates")

    def test_two_student_policy_rejects_refreshing_dropped_candidate(self) -> None:
        # Given: retention scorer that drops candidate at position 2; refresh scorer heavily prefers it.
        from future_utility.stagea_retention_student import (
            DEFAULT_RETENTION_FEATURE_DIM,
            StageARetentionStudentScorer,
        )
        from future_utility.stageb_refresh_scheduler import (
            StageBRefreshSchedulerConfig,
            run_refresh_scheduler,
        )
        from future_utility.stageb_refresh_student import (
            DEFAULT_FEATURE_DIM,
            StageBRefreshStudentScorer,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            ret_ckpt = root / "retention"
            ref_ckpt = root / "refresh"

            # Retention scorer: score position 6 (index 1) higher by using absolute_position feature (index 6).
            ret_scorer = StageARetentionStudentScorer(feature_dim=DEFAULT_RETENTION_FEATURE_DIM, layer_indices=(0, 1))
            with torch.no_grad():
                ret_scorer.network[0].weight.zero_()
                ret_scorer.network[0].bias.zero_()
                ret_scorer.network[0].weight[0, 6] = 10.0
                ret_scorer.network[2].weight.zero_()
                ret_scorer.network[2].bias.zero_()
                ret_scorer.network[2].weight[0, 0] = 1.0
            ret_scorer.save_pretrained(ret_ckpt)

            # Refresh scorer: heavily prefers position 2 (index 0) via age feature (index 4 in stageb).
            ref_scorer = StageBRefreshStudentScorer(feature_dim=DEFAULT_FEATURE_DIM, layer_indices=(0, 1))
            with torch.no_grad():
                ref_scorer.network[0].weight.zero_()
                ref_scorer.network[0].bias.zero_()
                ref_scorer.network[0].weight[0, 4] = -10.0
                ref_scorer.network[0].bias[0] = 5.0
                ref_scorer.network[2].weight.zero_()
                ref_scorer.network[2].bias.zero_()
                ref_scorer.network[2].weight[0, 0] = 1.0
            ref_scorer.save_pretrained(ref_ckpt, {"stage": "B"})

            artifact = _stageb_artifact()

            # When: two-student policy runs with retention_ratio=0.5 (keep 1 of 2 candidates).
            report = run_refresh_scheduler(
                (artifact,),
                StageBRefreshSchedulerConfig(
                    policy="two-student",
                    budget=2,
                    threshold=0.0,
                    period=0,
                    student_checkpoint=ref_ckpt,
                    retention_checkpoint=ret_ckpt,
                    retention_ratio=0.5,
                ),
            )

        # Then: position 2 is dropped by retention and cannot appear in selected refresh positions.
        step = report.steps[0]
        dropped = frozenset(step.dropped_candidate_positions or ())
        selected = frozenset(step.selected_candidate_positions)
        self.assertGreater(len(dropped), 0, "at least one candidate should be dropped")
        self.assertTrue(selected.isdisjoint(dropped), "dropped candidate must not be refreshed")

    def test_missing_external_baseline_writes_structured_unavailable(self) -> None:
        # Given: an external baseline repo path that is absent.
        from future_utility.stageb_refresh_scheduler import write_baseline_status

        with tempfile.TemporaryDirectory() as tmp_dir:
            out = Path(tmp_dir) / "baseline.json"

            # When: baseline status is written.
            result = write_baseline_status("fast-dllm", Path("/nonexistent/fast-dllm"), out)
            payload = json.loads(out.read_text(encoding="utf-8"))

        # Then: it is a structured unavailable result, not a silent run success.
        self.assertEqual(result.status, "baseline_unavailable")
        self.assertEqual(payload["status"], "baseline_unavailable")
        self.assertEqual(payload["baseline"], "fast-dllm")
        self.assertIn("command_placeholder", payload)

    def test_cli_writes_scheduler_and_missing_baseline_json(self) -> None:
        # Given: a trace directory containing one Stage-B artifact.
        from future_utility.stageb_refresh_records import save_stageb_refresh_artifact

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            trace = root / "trace"
            trace.mkdir()
            save_stageb_refresh_artifact(_stageb_artifact(), trace / "record.pt")
            scheduler_out = root / "scheduler.json"
            baseline_out = root / "baseline.json"

            # When: the CLI runs the scheduler and the missing-baseline guard.
            scheduler = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "future_utility.stageb_cli",
                    "run-scheduler",
                    "--trace",
                    str(trace),
                    "--policy",
                    "online-proxy",
                    "--budget",
                    "4",
                    "--period",
                    "8",
                    "--out",
                    str(scheduler_out),
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            baseline = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "future_utility.stageb_cli",
                    "run-baseline",
                    "--baseline",
                    "fast-dllm",
                    "--repo",
                    "/nonexistent/fast-dllm",
                    "--out",
                    str(baseline_out),
                ],
                check=False,
                capture_output=True,
                text=True,
            )

            # Then: JSON artifacts carry the required public fields.
            self.assertEqual(scheduler.returncode, 0, scheduler.stderr)
            scheduler_payload = json.loads(scheduler_out.read_text(encoding="utf-8"))
            self.assertEqual(scheduler_payload["stage"], "B")
            self.assertEqual(scheduler_payload["policy"], "online-proxy")
            self.assertLessEqual(scheduler_payload["max_refresh_per_step"], 4)
            self.assertNotEqual(baseline.returncode, 0)
            baseline_payload = json.loads(baseline_out.read_text(encoding="utf-8"))
            self.assertEqual(baseline_payload["status"], "baseline_unavailable")


if __name__ == "__main__":
    unittest.main()
