from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F


class StageBFiniteTeacherTests(unittest.TestCase):
    def test_signed_singleton_delta_nll_matches_hand_computation(self) -> None:
        # Given: a deterministic mixed-cache replay with one helpful and one harmful refresh.
        from future_utility.stageb_partial_refresh import StageBPartialRefreshExecutor, StageBPartialRefreshRequest
        from future_utility.stageb_refresh_teachers import StageBFiniteTeacherRequest, build_finite_singleton_refresh_labels

        trace = _trace_artifact()
        model = _FiniteToyModel()
        dense = model.recompute_full_layer_path(trace.input_ids)
        current_cache = _current_cache_with_signed_effects(dense.layer_path)
        observed_mask = torch.tensor([[True, False], [False, True]], dtype=torch.bool)
        executor = StageBPartialRefreshExecutor(model)

        # When: finite singleton labels are computed by replaying R0 and R0 union {i}.
        labels = build_finite_singleton_refresh_labels(
            StageBFiniteTeacherRequest(
                trace_record=trace,
                executor=executor,
                current_cache=current_cache,
                observed_mask=observed_mask,
            )
        )

        # Then: the signed primary and KL secondary match hand-computed replay losses.
        targets = torch.tensor([1, 2], dtype=torch.long)
        base = executor.replay(
            StageBPartialRefreshRequest(
                input_ids=trace.input_ids,
                current_cache=current_cache,
                active_query_positions=trace.active_query_positions,
                candidate_positions=tuple(candidate.position for candidate in trace.candidate_positions),
                base_refresh_positions=trace.base_refresh_set,
            )
        )
        singleton = executor.replay(
            StageBPartialRefreshRequest(
                input_ids=trace.input_ids,
                current_cache=current_cache,
                active_query_positions=trace.active_query_positions,
                candidate_positions=tuple(candidate.position for candidate in trace.candidate_positions),
                base_refresh_positions=trace.base_refresh_set,
                singleton_candidate_position=0,
            )
        )
        base_q = base.logits[list(trace.active_query_positions)]
        singleton_q = singleton.logits[list(trace.active_query_positions)]
        expected_delta = F.cross_entropy(base_q, targets, reduction="sum") - F.cross_entropy(
            singleton_q,
            targets,
            reduction="sum",
        )
        expected_kl = F.kl_div(
            F.log_softmax(singleton_q, dim=-1),
            F.softmax(base_q, dim=-1),
            reduction="none",
        ).sum()

        self.assertEqual(labels.artifact.refresh_value_source, "finite_delta_nll_singleton")
        torch.testing.assert_close(labels.artifact.utility_raw[0, 0], expected_delta)
        torch.testing.assert_close(labels.kl_secondary[0, 0], expected_kl)
        self.assertTrue(labels.artifact.observed_mask[0, 0])
        self.assertFalse(labels.artifact.observed_mask[0, 1])
        self.assertEqual(float(labels.artifact.utility_normalized[0, 1].item()), 0.0)
        self.assertTrue(torch.isnan(labels.kl_secondary[0, 1]))
        self.assertLess(float(labels.artifact.utility_raw[1, 1].item()), 0.0)
        self.assertEqual(labels.artifact.cost_metadata["num_replays"], 4)
        self.assertEqual(labels.artifact.cost_metadata["kl_secondary_present"], True)
        self.assertEqual(labels.artifact.raw_metadata["primary_value_semantics"], "signed_delta_nll")
        self.assertEqual(labels.artifact.scheduler_metadata["interaction_diagnostic_trainable"], False)

    def test_rejects_clamped_positive_risk_as_primary_refresh_value(self) -> None:
        # Given: an artifact marked as positive-risk clamped instead of signed ΔNLL.
        from future_utility.records import RecordSchemaError
        from future_utility.stageb_refresh_teachers import assert_primary_student_trainable_finite

        artifact = _trace_artifact(
            refresh_value_source="finite_delta_nll_singleton",
            utility_raw=torch.tensor([[0.0, 1.5], [0.25, 0.0]], dtype=torch.float32),
            utility_normalized=torch.tensor([[0.0, 1.0], [0.2, 0.0]], dtype=torch.float32),
            raw_metadata_extra={"primary_value_semantics": "clamped_positive_risk"},
            cost_metadata_extra={"finite_policy": "singleton_sparse"},
        )

        # When / Then: the primary finite-label guard rejects the unsigned substitute.
        with self.assertRaises(RecordSchemaError) as caught:
            assert_primary_student_trainable_finite(artifact)
        self.assertIn("signed_delta_nll", str(caught.exception))

    def test_cli_label_finite_writes_requested_output_directory(self) -> None:
        # Given: a fresh synthetic trace directory.
        from future_utility.stageb_refresh_trace import StageBTraceConfig, collect_stageb_refresh_trace

        with tempfile.TemporaryDirectory() as tmp_dir:
            dataset = _dataset(Path(tmp_dir))
            trace_dir = Path(tmp_dir) / "trace"
            label_dir = Path(tmp_dir) / "labels"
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

            # When: the public CLI labels the trace.
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "future_utility.stageb_cli",
                    "label-finite",
                    "--trace",
                    str(trace_dir),
                    "--out",
                    str(label_dir),
                ],
                check=False,
                capture_output=True,
                text=True,
            )

            # Then: parseable JSON points at finite label artifacts in the requested directory.
            self.assertEqual(result.returncode, 0, result.stderr)
            payload = json.loads(result.stdout)
            self.assertEqual(payload["stage"], "B")
            self.assertEqual(payload["signal"], "finite_delta_nll_singleton")
            self.assertGreater(payload["labels_written"], 0)
            paths = [Path(item) for item in payload["paths"]]
            self.assertTrue(paths)
            self.assertTrue(all(path.parent == label_dir for path in paths))
            self.assertTrue(all(path.exists() for path in paths))
            first_payload = torch.load(paths[0], map_location="cpu", weights_only=True)
            self.assertIn("finite_current_hidden_states", first_payload)
            self.assertIn("finite_dense_hidden_states", first_payload)
            self.assertEqual(first_payload["raw_metadata"]["replay_state_source"], "finite_replay_payload")

    def test_label_finite_rejects_trace_without_replay_payload(self) -> None:
        # Given: a Stage-B trace artifact with only policy age metadata and no replay tensors.
        from future_utility.records import RecordSchemaError
        from future_utility.stageb_refresh_records import save_stageb_refresh_artifact
        from future_utility.stageb_refresh_teachers import write_finite_refresh_labels

        with tempfile.TemporaryDirectory() as tmp_dir:
            trace_path = Path(tmp_dir) / "trace.pt"
            save_stageb_refresh_artifact(_trace_artifact(), trace_path)

            # When / Then: finite labeling fails closed instead of fabricating cache state.
            with self.assertRaises(RecordSchemaError) as caught:
                write_finite_refresh_labels(trace_path, Path(tmp_dir) / "labels")
        self.assertIn("finite_replay_payload", str(caught.exception))


class _FiniteToyModel:
    def recompute_full_layer_path(self, input_ids: torch.Tensor) -> "StageBLayerPathReplay":
        from future_utility.stageb_partial_refresh import StageBLayerPathCache, StageBLayerPathReplay

        tokens = input_ids.to(dtype=torch.float32)
        positions = torch.arange(input_ids.numel(), dtype=torch.float32)
        base_hidden = torch.stack((tokens * 0.1 + positions, tokens * 0.2 - positions), dim=-1)
        layer_path = StageBLayerPathCache(
            key_states=torch.stack((base_hidden + 1.0, base_hidden + 2.0)),
            value_states=torch.stack((base_hidden + 3.0, base_hidden + 4.0)),
            attention_outputs=torch.stack((base_hidden + 5.0, base_hidden + 6.0)),
            ffn_outputs=torch.stack((base_hidden + 7.0, base_hidden + 8.0)),
            hidden_states=torch.stack((base_hidden + 9.0, base_hidden + 10.0)),
            cache_age=torch.zeros((2, input_ids.numel()), dtype=torch.long),
        )
        return StageBLayerPathReplay(logits=self.logits_from_layer_path(layer_path), layer_path=layer_path)

    def logits_from_layer_path(self, layer_path: "StageBLayerPathCache") -> torch.Tensor:
        final_hidden = layer_path.hidden_states[-1]
        influence = torch.stack(
            (
                final_hidden[:, 0].mean() * 0.15,
                final_hidden[:, 1].mean() * 0.35,
                final_hidden[:, 0].mean() * -0.20,
            )
        )
        projection = torch.tensor(
            [[0.4, -0.2, 0.1], [-0.1, 0.5, 0.2]],
            dtype=final_hidden.dtype,
            device=final_hidden.device,
        )
        return final_hidden @ projection + influence


def _current_cache_with_signed_effects(cache: "StageBLayerPathCache") -> "StageBLayerPathCache":
    from future_utility.stageb_partial_refresh import StageBLayerPathCache

    hidden = cache.hidden_states.clone()
    hidden[:, 0, 1] -= 12.0
    hidden[:, 1, 1] += 16.0
    return StageBLayerPathCache(
        key_states=cache.key_states.clone(),
        value_states=cache.value_states.clone(),
        attention_outputs=cache.attention_outputs.clone(),
        ffn_outputs=cache.ffn_outputs.clone(),
        hidden_states=hidden,
        cache_age=torch.full_like(cache.cache_age, 5),
    )


def _trace_artifact(
    *,
    refresh_value_source: str = "unlabeled_trace",
    utility_raw: torch.Tensor | None = None,
    utility_normalized: torch.Tensor | None = None,
    raw_metadata_extra: dict[str, bool | float | int | str] | None = None,
    cost_metadata_extra: dict[str, bool | float | int | str] | None = None,
) -> "StageBRefreshDecisionArtifact":
    from future_utility.stageb_refresh_records import (
        StageBDensePseudoTarget,
        StageBMixedCacheState,
        StageBRefreshCandidatePosition,
        StageBRefreshDecisionArtifact,
    )

    raw_metadata = {"teacher_target_source": "dense_pseudo_targets"}
    cost_metadata = {"backend": "toy", "uses_gold_teacher_input": False}
    if raw_metadata_extra is not None:
        raw_metadata.update(raw_metadata_extra)
    if cost_metadata_extra is not None:
        cost_metadata.update(cost_metadata_extra)
    raw = utility_raw if utility_raw is not None else torch.zeros((2, 2), dtype=torch.float32)
    normalized = utility_normalized if utility_normalized is not None else torch.zeros((2, 2), dtype=torch.float32)
    return StageBRefreshDecisionArtifact(
        sample_id="toy-0",
        dataset_name="toy",
        split="test",
        model_name="toy-model",
        decoding_config_hash="toy-hash",
        input_ids=torch.tensor([5, 7, 11, 13], dtype=torch.long),
        prompt_len=0,
        block_index=0,
        decision_step=1,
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
            cache_age=torch.ones((2, 2), dtype=torch.long),
            last_refresh_step=torch.zeros((2, 2), dtype=torch.long),
        ),
        layer_indices=(0, 1),
        refresh_value_source=refresh_value_source,
        utility_raw=raw,
        utility_normalized=normalized,
        observed_mask=torch.ones((2, 2), dtype=torch.bool),
        raw_metadata=raw_metadata,
        cost_metadata=cost_metadata,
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
