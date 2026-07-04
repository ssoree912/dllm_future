from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from tests.future_utility.test_stageb_finite_teacher import _trace_artifact


class StageBHiddenStudentFeatureTests(unittest.TestCase):
    def test_builds_hidden_features_from_finite_label_payload(self) -> None:
        # Given: a finite teacher label that carries persisted current hidden states.
        from future_utility.stageb_refresh_records import save_stageb_refresh_artifact
        from future_utility.stageb_hidden_student_features import (
            load_stageb_hidden_student_feature_batch,
            write_stageb_hidden_student_features,
        )
        from future_utility.stageb_finite_replay import finite_replay_payload_from_trace_state
        from future_utility.stageb_refresh_teachers import FINITE_TEACHER_NAME

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            label = _trace_artifact(
                refresh_value_source=FINITE_TEACHER_NAME,
                raw_metadata_extra={"primary_value_semantics": "signed_delta_nll", "signed": True},
                cost_metadata_extra={"finite_policy": "singleton_sparse"},
            )
            replay = finite_replay_payload_from_trace_state(
                label.input_ids,
                len(label.layer_indices),
                label.candidate_positions,
                label.mixed_cache_state.cache_age,
                label.mixed_cache_state.last_refresh_step,
            )
            label = replace(label, finite_replay_payload=replay)
            labels = root / "labels"
            features = root / "features"
            save_stageb_refresh_artifact(label, labels / "label.pt")

            # When: hidden student features are built from the finite label payload.
            summary = write_stageb_hidden_student_features(labels, features)
            batch = load_stageb_hidden_student_feature_batch(features / "label-hidden-student-features.pt")
            payload = torch.load(features / "label-hidden-student-features.pt", map_location="cpu", weights_only=True)

        # Then: candidate and active tensors come from current hidden states, not synthetic priors.
        self.assertEqual(summary["features_written"], 1)
        self.assertEqual(tuple(batch.features.candidate_hidden.shape), (2, 2, 2))
        self.assertEqual(tuple(batch.features.active_summary.shape), (2, 2))
        expected_candidates = replay.current_cache.hidden_states[:, [0, 1], :]
        expected_active = replay.current_cache.hidden_states[:, [2, 3], :].mean(dim=1)
        torch.testing.assert_close(batch.features.candidate_hidden, expected_candidates)
        torch.testing.assert_close(batch.features.active_summary, expected_active)
        self.assertNotIn("finite_current_hidden_states", payload)

    def test_builds_real_hidden_features_from_model_forward(self) -> None:
        # Given: a finite teacher label and a model output with layer-input hidden states.
        from future_utility.stageb_real_hidden_student_features import (
            write_stageb_real_hidden_student_features_from_model,
        )
        from future_utility.stageb_refresh_records import save_stageb_refresh_artifact
        from future_utility.stageb_refresh_teachers import FINITE_TEACHER_NAME
        from future_utility.stageb_hidden_student_features import load_stageb_hidden_student_feature_batch

        class Output:
            def __init__(self, hidden_states: tuple[torch.Tensor, ...]) -> None:
                self.hidden_states = hidden_states

        class Model:
            device = torch.device("cpu")

            def __call__(
                self,
                input_ids: torch.Tensor,
                *,
                attention_mask: torch.Tensor,
                output_hidden_states: bool,
                use_cache: bool,
                return_dict: bool,
            ) -> Output:
                del attention_mask, use_cache, return_dict
                if not output_hidden_states:
                    raise AssertionError("expected output_hidden_states=True")
                seq_len = input_ids.size(1)
                hidden_states = (
                    torch.zeros((1, seq_len, 4), dtype=torch.float32),
                    torch.arange(seq_len * 4, dtype=torch.float32).reshape(1, seq_len, 4),
                    torch.arange(seq_len * 4, dtype=torch.float32).reshape(1, seq_len, 4) + 1000.0,
                )
                return Output(hidden_states)

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            label = _trace_artifact(
                refresh_value_source=FINITE_TEACHER_NAME,
                raw_metadata_extra={"primary_value_semantics": "signed_delta_nll", "signed": True},
                cost_metadata_extra={"finite_policy": "singleton_sparse"},
            )
            labels = root / "labels"
            features = root / "features"
            save_stageb_refresh_artifact(label, labels / "label.pt")

            # When: real hidden features are built from the model forward output.
            summary = write_stageb_real_hidden_student_features_from_model(
                labels=labels,
                out=features,
                model=Model(),
            )
            batch = load_stageb_hidden_student_feature_batch(
                features / "label-real-hidden-student-features.pt"
            )

        # Then: feature tensors use the same layer input hidden state seen at inference.
        self.assertEqual(summary["features_written"], 1)
        self.assertEqual(summary["hidden_dims"], ["4"])
        self.assertEqual(tuple(batch.features.candidate_hidden.shape), (2, 2, 4))
        torch.testing.assert_close(
            batch.features.candidate_hidden[0],
            torch.zeros((2, 4)),
        )
        torch.testing.assert_close(
            batch.features.candidate_hidden[1],
            torch.tensor([[0.0, 1.0, 2.0, 3.0], [4.0, 5.0, 6.0, 7.0]]),
        )

    def test_cli_builds_features_and_trains_hidden_student(self) -> None:
        # Given: finite labels with persisted current hidden states.
        from future_utility.stageb_finite_replay import finite_replay_payload_from_trace_state
        from future_utility.stageb_refresh_records import save_stageb_refresh_artifact
        from future_utility.stageb_refresh_teachers import FINITE_TEACHER_NAME

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            label = _trace_artifact(
                refresh_value_source=FINITE_TEACHER_NAME,
                raw_metadata_extra={"primary_value_semantics": "signed_delta_nll", "signed": True},
                cost_metadata_extra={"finite_policy": "singleton_sparse"},
            )
            replay = finite_replay_payload_from_trace_state(
                label.input_ids,
                len(label.layer_indices),
                label.candidate_positions,
                label.mixed_cache_state.cache_age,
                label.mixed_cache_state.last_refresh_step,
            )
            label = replace(label, finite_replay_payload=replay)
            labels = root / "labels"
            features = root / "features"
            checkpoint = root / "student"
            save_stageb_refresh_artifact(label, labels / "label.pt")

            # When: the public CLI builds hidden features and trains a hidden student.
            build = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "future_utility.stageb_cli",
                    "build-hidden-student-features",
                    "--labels",
                    str(labels),
                    "--out",
                    str(features),
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            train = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "future_utility.stageb_cli",
                    "train-hidden-student",
                    "--features",
                    str(features),
                    "--out",
                    str(checkpoint),
                    "--epochs",
                    "2",
                    "--device",
                    "cpu",
                ],
                check=False,
                capture_output=True,
                text=True,
            )

            # Then: a hidden-state checkpoint is written with inferred hidden width.
            self.assertEqual(build.returncode, 0, build.stderr)
            self.assertEqual(train.returncode, 0, train.stderr)
            config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
        self.assertEqual(config["checkpoint_schema"], "stageb_hidden_student_v1")
        self.assertEqual(config["hidden_dim"], 2)
        self.assertEqual(config["uses_current_hidden_state_at_inference"], True)


if __name__ == "__main__":
    unittest.main()
