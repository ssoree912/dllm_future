from __future__ import annotations

import unittest

import torch


class FutureUtilityInferenceContractTests(unittest.TestCase):
    def test_inference_contract_scores_from_hidden_states_without_attention(self) -> None:
        # Given: a saved teacher artifact and hidden states for candidate prefix positions.
        from future_utility.records import TeacherLabelArtifact
        from future_utility.student import FutureUtilityScorer
        from future_utility.teachers import TeacherName

        artifact = TeacherLabelArtifact(
            sample_id="smoke",
            dataset_name="synthetic",
            split="test",
            model_name="llada-smoke",
            decoding_config_hash="decode-sha",
            input_ids=torch.tensor([1, 2, 3], dtype=torch.long),
            prompt_len=2,
            confirmed_token_ids=torch.tensor([3], dtype=torch.long),
            decision_step=0,
            block_index=0,
            active_seq_idx=torch.tensor([0], dtype=torch.long),
            active_seq_mask=torch.tensor([True], dtype=torch.bool),
            active_q_mask=torch.tensor([[True, True, False]], dtype=torch.bool),
            candidate_indices=torch.tensor([0, 1], dtype=torch.long),
            decode_indices=torch.tensor([2], dtype=torch.long),
            layer_indices=(0,),
            hidden_states=torch.tensor([[[0.0, 1.0], [2.0, 0.5]]], dtype=torch.float32),
            logits_full=torch.zeros((1, 4), dtype=torch.float32),
            token_weights=torch.ones(1, dtype=torch.float32),
            teacher_name=TeacherName.GRADIENT,
            teacher_raw=torch.tensor([[0.25, 0.75]], dtype=torch.float32),
            teacher_norm=torch.tensor([[0.25, 0.75]], dtype=torch.float32),
            metadata={"uses_attention_at_inference": False},
        )
        scorer = FutureUtilityScorer(hidden_dim=2, scorer_dim=4, layer_indices=(0,))

        # When: inference scores are computed for the candidate set.
        scores = scorer.forward_layer(0, artifact.hidden_states, artifact.candidate_indices)

        # Then: the contract exposes no attention tensor and still returns one score per candidate.
        self.assertEqual(artifact.uses_attention_at_inference, False)
        self.assertEqual(tuple(scores.shape), (1, 2))


if __name__ == "__main__":
    unittest.main()
