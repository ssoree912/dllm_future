from __future__ import annotations

import unittest


class StageACandidateConstructionTests(unittest.TestCase):
    def test_response_nonactive_excludes_prompt_and_active(self) -> None:
        # Given: prompt, decoded response prefix, active block, and masked suffix.
        from future_utility.stagea_candidates import StageAFrameState, build_stagea_decision

        state = StageAFrameState(
            prompt_length=3,
            response_length=7,
            active_block_start=2,
            active_block_end=4,
            decoded_positions=(0, 1),
            mask_positions=(4, 5, 6),
            block_index=1,
            total_blocks=4,
        )

        # When: candidates are built with the default response-nonactive scope.
        decision = build_stagea_decision(state)

        # Then: prompt and active block are protected, not candidate keys.
        self.assertEqual(decision.candidate_scope, "response_nonactive")
        self.assertEqual(decision.candidate_positions, (3, 4, 7, 8, 9))
        self.assertEqual(decision.protected_positions, (0, 1, 2, 5, 6))
        self.assertNotIn(0, decision.candidate_positions)
        self.assertNotIn(5, decision.candidate_positions)
        self.assertNotIn(6, decision.candidate_positions)

    def test_rejects_overlapping_active_candidate_positions(self) -> None:
        # Given: a malformed frame that marks an active response token as decoded.
        from future_utility.records import RecordSchemaError
        from future_utility.stagea_candidates import StageAFrameState, build_stagea_decision

        state = StageAFrameState(
            prompt_length=3,
            response_length=6,
            active_block_start=2,
            active_block_end=4,
            decoded_positions=(0, 2),
            mask_positions=(4, 5),
        )

        # When / Then: candidate construction rejects protected/candidate overlap.
        with self.assertRaises(RecordSchemaError):
            build_stagea_decision(state)

    def test_rejects_positions_in_both_decoded_and_masked_sets(self) -> None:
        # Given: a response position assigned to both non-active regions.
        from future_utility.records import RecordSchemaError
        from future_utility.stagea_candidates import StageAFrameState

        # When / Then: the invalid sequence split is rejected before candidates exist.
        with self.assertRaises(RecordSchemaError):
            StageAFrameState(
                prompt_length=1,
                response_length=5,
                active_block_start=1,
                active_block_end=2,
                decoded_positions=(0, 3),
                mask_positions=(3, 4),
            )

    def test_all_nonactive_includes_prompt_while_default_does_not(self) -> None:
        # Given: a valid response layout with a non-active prefix and suffix.
        from future_utility.stagea_candidates import StageAFrameState, build_stagea_decision

        state = StageAFrameState(
            prompt_length=2,
            response_length=5,
            active_block_start=1,
            active_block_end=3,
            decoded_positions=(0,),
            mask_positions=(3, 4),
        )

        # When: decisions are built for the default and extension scopes.
        default_decision = build_stagea_decision(state)
        all_decision = build_stagea_decision(state, candidate_scope="all_nonactive")

        # Then: prompt candidates are only present in the extension scope.
        self.assertEqual(default_decision.candidate_positions, (2, 5, 6))
        self.assertEqual(all_decision.candidate_positions, (0, 1, 2, 5, 6))
        self.assertEqual(
            all_decision.candidate_regions,
            ("prompt", "prompt", "decoded_prefix", "masked_suffix", "masked_suffix"),
        )

    def test_regions_and_relative_distance_track_prefix_and_suffix(self) -> None:
        # Given: scalar priors aligned to response positions.
        from future_utility.stagea_candidates import StageAFrameState, build_stagea_decision

        state = StageAFrameState(
            prompt_length=3,
            response_length=6,
            active_block_start=2,
            active_block_end=4,
            decoded_positions=(0, 1),
            mask_positions=(4, 5),
            block_index=2,
            total_blocks=5,
            confidence_by_response_position=(0.8, 0.7, 0.6, 0.5, 0.4, 0.3),
            entropy_by_response_position=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6),
            key_norm_by_response_position=(1.0, 1.1, 1.2, 1.3, 1.4, 1.5),
            value_norm_by_response_position=(2.0, 2.1, 2.2, 2.3, 2.4, 2.5),
        )

        # When: response candidates are built.
        decision = build_stagea_decision(state)

        # Then: each candidate carries region labels and scalar priors.
        self.assertEqual(
            decision.candidate_regions,
            ("decoded_prefix", "decoded_prefix", "masked_suffix", "masked_suffix"),
        )
        self.assertEqual(
            tuple(candidate.priors.relative_distance_to_active for candidate in decision.candidates),
            (-2, -1, 1, 2),
        )
        self.assertEqual(
            tuple(candidate.priors.mask_status for candidate in decision.candidates),
            (False, False, True, True),
        )
        self.assertEqual(decision.candidates[0].priors.normalized_position, 3 / 8)
        self.assertEqual(decision.candidates[-1].priors.block_progress, 2 / 4)
        self.assertEqual(decision.candidates[-1].priors.confidence, 0.3)
        self.assertEqual(decision.candidates[-1].priors.entropy, 0.6)
        self.assertEqual(decision.candidates[-1].priors.key_norm, 1.5)
        self.assertEqual(decision.candidates[-1].priors.value_norm, 2.5)

    def test_rejects_invalid_active_range(self) -> None:
        # Given / When / Then: an empty active block is rejected at the typed boundary.
        from future_utility.records import RecordSchemaError
        from future_utility.stagea_candidates import StageAFrameState

        with self.assertRaises(RecordSchemaError):
            StageAFrameState(
                prompt_length=2,
                response_length=4,
                active_block_start=2,
                active_block_end=2,
                decoded_positions=(0, 1),
                mask_positions=(2, 3),
            )

    def test_rejects_unsupported_candidate_scope(self) -> None:
        # Given: a valid layout.
        from future_utility.records import RecordSchemaError
        from future_utility.stagea_candidates import StageAFrameState, build_stagea_decision

        state = StageAFrameState(
            prompt_length=2,
            response_length=4,
            active_block_start=1,
            active_block_end=3,
            decoded_positions=(0,),
            mask_positions=(3,),
        )

        # When / Then: an unknown scope raises a schema error.
        with self.assertRaises(RecordSchemaError):
            build_stagea_decision(state, candidate_scope="prompt_only")


if __name__ == "__main__":
    unittest.main()
