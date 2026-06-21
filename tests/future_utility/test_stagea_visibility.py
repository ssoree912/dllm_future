from __future__ import annotations

import unittest

import torch


class StageAVisibilityInterventionTests(unittest.TestCase):
    def test_all_keep_equals_dense_and_single_drop_masks_only_active_candidate_edges(self) -> None:
        # Given: toy attention logits with prompt, candidate, and active positions.
        from future_utility.stagea_visibility import (
            StageAVisibilityConfig,
            apply_visibility_intervention,
        )

        dense_logits = torch.arange(2 * 1 * 6 * 6, dtype=torch.float32).reshape(2, 1, 6, 6)
        all_keep = StageAVisibilityConfig(
            active_query_positions=(3, 4),
            candidate_positions=(1, 2, 5),
            retained_candidate_positions=(1, 2, 5),
            protected_prompt_positions=(0,),
            protected_active_positions=(3, 4),
            layer_indices=(1,),
        )
        single_drop = StageAVisibilityConfig(
            active_query_positions=(3, 4),
            candidate_positions=(1, 2, 5),
            evicted_candidate_positions=(2,),
            protected_prompt_positions=(0,),
            protected_active_positions=(3, 4),
            layer_indices=(1,),
        )

        # When: all candidates are retained and then one candidate key is dropped.
        all_keep_logits = apply_visibility_intervention(dense_logits, all_keep)
        single_drop_logits = apply_visibility_intervention(dense_logits, single_drop)

        # Then: all-keep is exactly dense, while single-drop only changes active-query edges.
        self.assertTrue(torch.equal(all_keep_logits, dense_logits))
        changed = torch.nonzero(single_drop_logits != dense_logits, as_tuple=False)
        self.assertEqual(
            tuple(tuple(int(value) for value in row.tolist()) for row in changed),
            ((1, 0, 3, 2), (1, 0, 4, 2)),
        )
        self.assertTrue(torch.isneginf(single_drop_logits[1, 0, 3, 2]))
        self.assertTrue(torch.isneginf(single_drop_logits[1, 0, 4, 2]))

    def test_rejects_token_replacement_intervention(self) -> None:
        # Given: a caller attempts legacy MASK-token replacement instead of visibility masking.
        from future_utility.records import RecordSchemaError
        from future_utility.stagea_visibility import assert_visibility_preserves_input_ids

        before = torch.tensor([11, 12, 13, 14], dtype=torch.long)
        after = torch.tensor([11, 99, 13, 14], dtype=torch.long)

        # When / Then: Stage-A visibility rejects any token-id mutation.
        with self.assertRaises(RecordSchemaError) as caught:
            assert_visibility_preserves_input_ids(before, after)
        self.assertIn("visibility intervention must not change input_ids", str(caught.exception))

    def test_prompt_and_active_positions_remain_visible_and_input_ids_unchanged(self) -> None:
        # Given: prompt and active keys are protected while a response candidate is evicted.
        from future_utility.stagea_visibility import (
            StageAVisibilityConfig,
            apply_visibility_intervention,
            assert_visibility_preserves_input_ids,
        )

        input_ids = torch.tensor([10, 11, 12, 13, 14, 15], dtype=torch.long)
        logits = torch.zeros((1, 1, 6, 6), dtype=torch.float32)
        config = StageAVisibilityConfig(
            active_query_positions=(3, 4),
            candidate_positions=(2, 5),
            evicted_candidate_positions=(5,),
            protected_prompt_positions=(0, 1),
            protected_active_positions=(3, 4),
        )

        # When: the visibility intervention is applied.
        output = apply_visibility_intervention(logits, config)
        assert_visibility_preserves_input_ids(input_ids, input_ids.clone())

        # Then: prompt and active key columns remain dense-visible.
        self.assertTrue(torch.equal(output[:, :, :, 0], logits[:, :, :, 0]))
        self.assertTrue(torch.equal(output[:, :, :, 1], logits[:, :, :, 1]))
        self.assertTrue(torch.equal(output[:, :, :, 3], logits[:, :, :, 3]))
        self.assertTrue(torch.equal(output[:, :, :, 4], logits[:, :, :, 4]))
        self.assertTrue(torch.isneginf(output[0, 0, 3, 5]))
        self.assertTrue(torch.isneginf(output[0, 0, 4, 5]))

    def test_rejects_unknown_evicted_candidate_and_protected_eviction(self) -> None:
        # Given / When / Then: malformed visibility requests fail at the typed boundary.
        from future_utility.records import RecordSchemaError
        from future_utility.stagea_visibility import StageAVisibilityConfig

        with self.assertRaises(RecordSchemaError):
            StageAVisibilityConfig(
                active_query_positions=(2,),
                candidate_positions=(0, 1),
                evicted_candidate_positions=(3,),
            )
        with self.assertRaises(RecordSchemaError):
            StageAVisibilityConfig(
                active_query_positions=(2,),
                candidate_positions=(0, 1),
                evicted_candidate_positions=(0,),
                protected_prompt_positions=(0,),
            )


if __name__ == "__main__":
    unittest.main()
