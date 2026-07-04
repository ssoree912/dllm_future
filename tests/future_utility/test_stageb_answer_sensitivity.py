from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from tests.future_utility.test_stageb_refresh_records import _stageb_artifact


class StageBAnswerSensitivityTests(unittest.TestCase):
    def test_build_answer_outcomes_from_eval_results_uses_doc_id_sample_ids(self) -> None:
        # Given: paired eval result JSON where dense is correct and compressed is wrong for doc 7.
        from future_utility.stageb_answer_sensitivity import write_answer_outcomes_from_eval_results

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            baseline = root / "baseline.json"
            compressed = root / "compressed.json"
            out = root / "outcomes.json"
            baseline.write_text(
                json.dumps(
                    {
                        "samples": {
                            "gsm8k": [
                                {"doc_id": 7, "filter": "flexible-extract", "exact_match": 1.0}
                            ]
                        }
                    }
                ),
                encoding="utf-8",
            )
            compressed.write_text(
                json.dumps(
                    {
                        "samples": {
                            "gsm8k": [
                                {"doc_id": 7, "filter": "flexible-extract", "exact_match": 0.0}
                            ]
                        }
                    }
                ),
                encoding="utf-8",
            )

            # When: answer outcomes are generated for the Stage-B sample-id convention.
            summary = write_answer_outcomes_from_eval_results(
                baseline_results=baseline,
                compressed_results=compressed,
                out=out,
                task="gsm8k",
                metric="exact_match",
                filter_name="flexible-extract",
            )
            payload = json.loads(out.read_text(encoding="utf-8"))

        # Then: the manifest can directly drive answer-sensitive label reweighting.
        self.assertEqual(summary["samples_written"], 1)
        self.assertEqual(summary["critical_sample_count"], 1)
        self.assertEqual(payload["schema"], "stageb_answer_outcomes_v1")
        self.assertEqual(payload["samples"][0]["sample_id"], "sample-000007")
        self.assertTrue(payload["samples"][0]["baseline_correct"])
        self.assertFalse(payload["samples"][0]["compressed_correct"])

    def test_reweight_labels_boosts_full_correct_policy_wrong_samples(self) -> None:
        # Given: finite Stage-B labels and answer outcomes where full LLaDA is correct but the compressed policy is wrong.
        from future_utility.stageb_answer_sensitivity import write_answer_sensitive_refresh_labels
        from future_utility.stageb_refresh_records import load_stageb_refresh_artifact, save_stageb_refresh_artifact

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            labels = root / "finite"
            out = root / "answer-sensitive"
            labels.mkdir()
            artifact = _stageb_artifact()
            save_stageb_refresh_artifact(artifact, labels / "sample.pt")
            outcomes = root / "outcomes.json"
            outcomes.write_text(
                json.dumps(
                    {
                        "samples": [
                            {
                                "sample_id": artifact.sample_id,
                                "baseline_correct": True,
                                "compressed_correct": False,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            # When: labels are reweighted by answer sensitivity.
            summary = write_answer_sensitive_refresh_labels(labels, outcomes, out)
            loaded = load_stageb_refresh_artifact(out / "sample-answer_sensitive_delta_nll.pt")

        # Then: the signed utility is boosted while the trainable Stage-B shape is preserved.
        self.assertEqual(summary["signal"], "answer_sensitive_delta_nll")
        self.assertEqual(summary["critical_sample_count"], 1)
        torch.testing.assert_close(loaded.utility_raw, artifact.utility_raw * 4.0)
        self.assertEqual(loaded.refresh_value_source, "answer_sensitive_delta_nll")
        self.assertEqual(loaded.raw_metadata["primary_value_semantics"], "answer_weighted_signed_delta_nll")
        self.assertEqual(loaded.raw_metadata["answer_weight"], 4.0)
        self.assertEqual(loaded.cost_metadata["answer_outcome"], "baseline_correct_compressed_wrong")
        self.assertEqual(loaded.observed_mask.shape, artifact.observed_mask.shape)

    def test_reweight_labels_rejects_missing_outcome(self) -> None:
        # Given: finite Stage-B labels without a matching answer outcome.
        from future_utility.records import RecordSchemaError
        from future_utility.stageb_answer_sensitivity import write_answer_sensitive_refresh_labels
        from future_utility.stageb_refresh_records import save_stageb_refresh_artifact

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            labels = root / "finite"
            labels.mkdir()
            save_stageb_refresh_artifact(_stageb_artifact(), labels / "sample.pt")
            outcomes = root / "outcomes.json"
            outcomes.write_text(json.dumps({"samples": []}), encoding="utf-8")

            # When / Then: missing outcome data fails closed instead of silently using neutral labels.
            with self.assertRaises(RecordSchemaError) as caught:
                write_answer_sensitive_refresh_labels(labels, outcomes, root / "out")
        self.assertIn("answer outcome", str(caught.exception))

    def test_cli_emits_answer_sensitive_label_summary(self) -> None:
        # Given: finite labels and a minimal answer-outcome manifest.
        from future_utility.stageb_refresh_records import save_stageb_refresh_artifact

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            labels = root / "finite"
            out = root / "answer-sensitive"
            labels.mkdir()
            artifact = _stageb_artifact()
            save_stageb_refresh_artifact(artifact, labels / "sample.pt")
            outcomes = root / "outcomes.json"
            outcomes.write_text(
                json.dumps(
                    {
                        "samples": [
                            {
                                "sample_id": artifact.sample_id,
                                "baseline_correct": True,
                                "compressed_correct": True,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            # When: the public Stage-B CLI is driven through the new label command.
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "future_utility.stageb_cli",
                    "label-answer-sensitive",
                    "--labels",
                    str(labels),
                    "--outcomes",
                    str(outcomes),
                    "--out",
                    str(out),
                ],
                check=True,
                capture_output=True,
                text=True,
            )

        # Then: the CLI reports the answer-sensitive teacher contract.
        payload = json.loads(result.stdout)
        self.assertEqual(payload["signal"], "answer_sensitive_delta_nll")
        self.assertEqual(payload["labels_written"], 1)
        self.assertEqual(payload["preserved_sample_count"], 1)

    def test_cli_builds_answer_outcome_manifest(self) -> None:
        # Given: paired eval result JSON files for the same task/filter.
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            baseline = root / "baseline.json"
            compressed = root / "compressed.json"
            out = root / "outcomes.json"
            baseline.write_text(
                json.dumps(
                    {
                        "samples": {
                            "math-500": [
                                {
                                    "doc_id": 3,
                                    "filter": "none",
                                    "exact_match": 1.0,
                                    "math_verify": 1.0,
                                }
                            ]
                        }
                    }
                ),
                encoding="utf-8",
            )
            compressed.write_text(
                json.dumps(
                    {
                        "samples": {
                            "math-500": [
                                {
                                    "doc_id": 3,
                                    "filter": "none",
                                    "exact_match": 1.0,
                                    "math_verify": 0.0,
                                }
                            ]
                        }
                    }
                ),
                encoding="utf-8",
            )

            # When: the public Stage-B CLI builds an answer-outcome manifest.
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "future_utility.stageb_cli",
                    "build-answer-outcomes",
                    "--baseline-results",
                    str(baseline),
                    "--compressed-results",
                    str(compressed),
                    "--task",
                    "math-500",
                    "--metric",
                    "math_verify",
                    "--filter",
                    "none",
                    "--out",
                    str(out),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            payload = json.loads(result.stdout)
            manifest = json.loads(out.read_text(encoding="utf-8"))

        # Then: the CLI reports and writes the sample-level correctness comparison.
        self.assertEqual(payload["samples_written"], 1)
        self.assertEqual(payload["compressed_only_correct_sample_count"], 0)
        self.assertEqual(manifest["samples"][0]["sample_id"], "sample-000003")
        self.assertTrue(manifest["samples"][0]["baseline_correct"])
        self.assertFalse(manifest["samples"][0]["compressed_correct"])


if __name__ == "__main__":
    unittest.main()
