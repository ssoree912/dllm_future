from __future__ import annotations

from dataclasses import replace
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from future_utility.stageb_refresh_contracts import StageBRefreshDecisionArtifact


class StageBRefreshProxyTests(unittest.TestCase):
    def test_online_exposure_reader_product_self_resets_after_refresh(self) -> None:
        # Given: one stale candidate and one candidate refreshed at the current step.
        from future_utility.stageb_refresh_proxy import (
            build_online_refresh_proxy,
        )

        trace = _trace_artifact(
            cache_age=torch.tensor([[4, 0], [5, 0]], dtype=torch.long),
            last_refresh_step=torch.tensor([[1, 9], [1, 9]], dtype=torch.long),
            decision_step=9,
        )

        # When: online deployable exposure-reader product scores are computed.
        proxy = build_online_refresh_proxy(trace)

        # Then: the refreshed token's exposure and product collapse to zero.
        self.assertEqual(proxy.deployability, "online_deployable")
        self.assertTrue(torch.all(proxy.changed_context_exposure[:, 0] > 0.0))
        torch.testing.assert_close(proxy.changed_context_exposure[:, 1], torch.zeros(2))
        torch.testing.assert_close(proxy.online_product[:, 1], torch.zeros(2))
        self.assertGreater(float(proxy.online_product[:, 0].mean().item()), 0.0)

    def test_deployment_scheduler_rejects_same_step_full_attention_proxy(self) -> None:
        # Given: a proxy artifact whose scheduler-facing feature is diagnostic only.
        from future_utility.records import RecordSchemaError
        from future_utility.stageb_refresh_proxy import build_proxy_artifact
        from future_utility.stageb_refresh_proxy_deployment import select_deployable_scheduler_proxy

        artifact = build_proxy_artifact(_trace_artifact())
        diagnostic_artifact = replace(
            artifact,
            scheduler_metadata={
                **artifact.scheduler_metadata,
                "deployment_proxy_feature": "same_step_full_attention",
            },
        )

        # When / Then: the deployment selector rejects it before scheduling.
        with self.assertRaises(RecordSchemaError) as caught:
            select_deployable_scheduler_proxy(diagnostic_artifact)
        self.assertIn("online_deployable", str(caught.exception))

    def test_proxy_layer_guard_rejects_same_step_full_attention_proxy(self) -> None:
        # Given: a same-step full-attention proxy enum that is diagnostic only.
        from future_utility.records import RecordSchemaError
        from future_utility.stageb_refresh_proxy import (
            ProxyFeatureKind,
            assert_deployable_scheduler_proxy,
        )

        # When / Then: deployment-mode scheduling rejects it as a feature.
        with self.assertRaises(RecordSchemaError) as caught:
            assert_deployable_scheduler_proxy(ProxyFeatureKind.SAME_STEP_FULL_ATTENTION)
        self.assertIn("online_deployable", str(caught.exception))

    def test_offline_measured_proxy_requires_fresh_and_cache_tensors(self) -> None:
        # Given: a trace without fresh/cache tensors available to deployment.
        from future_utility.records import RecordSchemaError
        from future_utility.stageb_refresh_proxy import build_offline_measured_proxy

        trace = _trace_artifact()

        # When / Then: the offline measured drift proxy fails at the measurement boundary.
        with self.assertRaises(RecordSchemaError) as caught:
            build_offline_measured_proxy(trace, fresh_cache_summary=None, stale_cache_summary=None)
        self.assertIn("fresh_cache_summary", str(caught.exception))

    def test_offline_measured_proxy_computes_drift_product_and_mechanistic_diagnostics(self) -> None:
        # Given: offline fresh/cache summaries and same-step reader diagnostics.
        from future_utility.stageb_refresh_proxy import build_offline_measured_proxy

        trace = _trace_artifact()
        fresh = torch.tensor(
            [[[3.0, 5.0], [7.0, 11.0]], [[13.0, 17.0], [19.0, 23.0]]],
            dtype=torch.float32,
        )
        stale = torch.tensor(
            [[[1.0, 2.0], [5.0, 5.0]], [[11.0, 13.0], [17.0, 19.0]]],
            dtype=torch.float32,
        )
        sensitivity = torch.tensor([[0.25, 1.0], [4.0, 9.0]], dtype=torch.float32)

        # When: the measured offline proxy stack is computed.
        proxy = build_offline_measured_proxy(
            trace,
            fresh_cache_summary=fresh,
            stale_cache_summary=stale,
            same_step_full_attention=sensitivity,
        )

        # Then: true drift, sensitivity product, and V/K diagnostics remain non-deployable.
        expected_drift = torch.tensor([[2.5, 4.0], [3.0, 3.0]], dtype=torch.float32)
        torch.testing.assert_close(proxy.true_drift, expected_drift)
        torch.testing.assert_close(proxy.true_sensitivity, sensitivity)
        torch.testing.assert_close(proxy.drift_sensitivity_product, expected_drift * sensitivity)
        torch.testing.assert_close(proxy.mechanistic_v_side, expected_drift)
        torch.testing.assert_close(proxy.mechanistic_k_side, expected_drift * torch.sqrt(sensitivity))
        self.assertEqual(proxy.deployability, "offline_measured")

    def test_cli_label_proxy_writes_deployability_metadata(self) -> None:
        # Given: a fresh synthetic trace directory.
        from future_utility.stageb_refresh_trace import StageBTraceConfig, collect_stageb_refresh_trace

        with tempfile.TemporaryDirectory() as tmp_dir:
            dataset = _dataset(Path(tmp_dir))
            trace_dir = Path(tmp_dir) / "trace"
            label_dir = Path(tmp_dir) / "proxy"
            collect_stageb_refresh_trace(
                StageBTraceConfig(
                    dataset_path=dataset,
                    out_dir=trace_dir,
                    limit=1,
                    max_new_tokens=16,
                    block_length=8,
                    policies=("dense",),
                )
            )

            # When: the public CLI labels proxy artifacts.
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "future_utility.stageb_cli",
                    "label-proxy",
                    "--trace",
                    str(trace_dir),
                    "--out",
                    str(label_dir),
                ],
                check=False,
                capture_output=True,
                text=True,
            )

            # Then: parseable JSON points at artifacts with deployment metadata.
            self.assertEqual(result.returncode, 0, result.stderr)
            payload = json.loads(result.stdout)
            self.assertEqual(payload["stage"], "B")
            self.assertEqual(payload["signal"], "online_refresh_proxy")
            self.assertGreater(payload["labels_written"], 0)
            self.assertEqual(payload["online_deployable"], True)
            self.assertEqual(payload["offline_measured_deployable"], False)
            paths = [Path(item) for item in payload["paths"]]
            self.assertTrue(all(path.parent == label_dir for path in paths))
            self.assertTrue(all(path.exists() for path in paths))


def _trace_artifact(
    *,
    cache_age: torch.Tensor | None = None,
    last_refresh_step: torch.Tensor | None = None,
    decision_step: int = 1,
) -> "StageBRefreshDecisionArtifact":
    from future_utility.stageb_refresh_records import (
        StageBDensePseudoTarget,
        StageBMixedCacheState,
        StageBRefreshCandidatePosition,
        StageBRefreshDecisionArtifact,
    )

    ages = cache_age if cache_age is not None else torch.ones((2, 2), dtype=torch.long)
    refresh_steps = (
        last_refresh_step
        if last_refresh_step is not None
        else torch.zeros((2, 2), dtype=torch.long)
    )
    return StageBRefreshDecisionArtifact(
        sample_id="toy-0",
        dataset_name="toy",
        split="test",
        model_name="toy-model",
        decoding_config_hash="toy-hash",
        input_ids=torch.tensor([5, 7, 11, 13], dtype=torch.long),
        prompt_len=0,
        block_index=0,
        decision_step=decision_step,
        candidate_scope="response_nonactive",
        candidate_positions=(
            StageBRefreshCandidatePosition(position=0, region="decoded_prefix"),
            StageBRefreshCandidatePosition(position=1, region="decoded_prefix"),
        ),
        active_query_positions=(2, 3),
        base_refresh_set=(2, 3),
        dense_pseudo_targets=(
            StageBDensePseudoTarget(position=2, token_id=1, event_step=1),
            StageBDensePseudoTarget(position=3, token_id=2, event_step=2),
        ),
        mixed_cache_state=StageBMixedCacheState(
            mixed_cache_policy="toy",
            cache_age=ages,
            last_refresh_step=refresh_steps,
        ),
        layer_indices=(0, 1),
        refresh_value_source="unlabeled_trace",
        utility_raw=torch.zeros((2, 2), dtype=torch.float32),
        utility_normalized=torch.zeros((2, 2), dtype=torch.float32),
        observed_mask=torch.ones((2, 2), dtype=torch.bool),
        raw_metadata={"teacher_target_source": "dense_pseudo_targets"},
        cost_metadata={"backend": "toy", "uses_gold_teacher_input": False},
        proxy_metadata={},
        scheduler_metadata={},
        coverage_metadata={"observed_fraction": 1.0},
    )


def _dataset(root: Path) -> Path:
    path = root / "samples.jsonl"
    path.write_text(json.dumps({"question": "What is 2 + 2?", "answer": "4"}) + "\n", encoding="utf-8")
    return path


if __name__ == "__main__":
    unittest.main()
