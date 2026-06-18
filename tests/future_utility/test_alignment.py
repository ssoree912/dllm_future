from __future__ import annotations

import unittest

import torch


class FutureUtilityAlignmentTests(unittest.TestCase):
    def test_candidate_hidden_states_selects_active_sequence_absolute_positions(self) -> None:
        # Given: two batch rows where only the second row is active for the oracle step.
        from future_utility.records import candidate_hidden_states

        hidden_states = torch.arange(2 * 2 * 5 * 3, dtype=torch.float32).reshape(2, 2, 5, 3)
        active_seq_idx = torch.tensor([1], dtype=torch.long)
        candidate_indices = torch.tensor([0, 3, 4], dtype=torch.long)

        # When: candidate hidden states are aligned back to the active sequence.
        selected = candidate_hidden_states(
            hidden_states,
            active_seq_idx=active_seq_idx,
            candidate_indices=candidate_indices,
        )

        # Then: the selected tensor is layer-major and uses absolute sequence positions.
        expected = hidden_states[1].index_select(dim=1, index=candidate_indices)
        self.assertTrue(torch.equal(selected, expected))
        self.assertEqual(tuple(selected.shape), (2, 3, 3))

    def test_candidate_hidden_states_rejects_multiple_active_sequences(self) -> None:
        # Given: a capture request with more than one active sequence.
        from future_utility.records import RecordSchemaError, candidate_hidden_states

        hidden_states = torch.zeros((2, 1, 4, 2), dtype=torch.float32)

        # When / Then: the schema helper rejects ambiguous batch alignment.
        with self.assertRaises(RecordSchemaError):
            candidate_hidden_states(
                hidden_states,
                active_seq_idx=torch.tensor([0, 1], dtype=torch.long),
                candidate_indices=torch.tensor([0, 1], dtype=torch.long),
            )


if __name__ == "__main__":
    unittest.main()
