from __future__ import annotations

import unittest

import torch


class StageBPartialRefreshExecutorTests(unittest.TestCase):
    def test_all_fresh_replay_equals_dense_logits(self) -> None:
        # Given: every token is in the active set, so the replay must refresh all paths.
        from future_utility.stageb_partial_refresh import (
            FullLayerPathRefresh,
            StageBPartialRefreshExecutor,
            StageBPartialRefreshRequest,
        )

        model = _ToyLayerPathModel()
        input_ids = torch.tensor([2, 4, 6], dtype=torch.long)
        dense = model.recompute_full_layer_path(input_ids)
        stale = _stale_cache(dense.layer_path)
        request = StageBPartialRefreshRequest(
            input_ids=input_ids,
            current_cache=stale,
            active_query_positions=(0, 1, 2),
            refresh_unit=FullLayerPathRefresh(),
        )

        # When: the partial-refresh executor replays the current cache.
        replay = StageBPartialRefreshExecutor(model).replay(request)

        # Then: the public logits match dense replay exactly.
        torch.testing.assert_close(replay.logits, dense.logits)
        self.assertEqual(replay.refreshed_positions, (0, 1, 2))

    def test_active_queries_are_always_fresh_when_base_refresh_omits_them(self) -> None:
        # Given: the caller's R0 omits one active query position.
        from future_utility.stageb_partial_refresh import (
            FullLayerPathRefresh,
            StageBPartialRefreshExecutor,
            StageBPartialRefreshRequest,
        )

        model = _ToyLayerPathModel()
        input_ids = torch.tensor([1, 3, 5], dtype=torch.long)
        dense = model.recompute_full_layer_path(input_ids)
        request = StageBPartialRefreshRequest(
            input_ids=input_ids,
            current_cache=_stale_cache(dense.layer_path),
            active_query_positions=(2,),
            candidate_positions=(0,),
            base_refresh_positions=(1,),
            refresh_unit=FullLayerPathRefresh(),
        )

        # When: replay runs with a malformed base refresh set.
        replay = StageBPartialRefreshExecutor(model).replay(request)

        # Then: active query 2 is still fresh and its age is reset.
        self.assertEqual(replay.refreshed_positions, (1, 2))
        _assert_position_matches(self, replay.layer_path, dense.layer_path, position=2)
        self.assertTrue(torch.equal(replay.layer_path.cache_age[:, 2], torch.zeros(2, dtype=torch.long)))

    def test_singleton_refresh_updates_full_layer_path_and_age(self) -> None:
        # Given: a mixed cache with stale candidate paths and active-query R0.
        from future_utility.stageb_partial_refresh import (
            FullLayerPathRefresh,
            StageBPartialRefreshExecutor,
            StageBPartialRefreshRequest,
        )

        model = _ToyLayerPathModel()
        input_ids = torch.tensor([2, 3, 7, 11], dtype=torch.long)
        dense = model.recompute_full_layer_path(input_ids)
        stale = _stale_cache(dense.layer_path)
        request = StageBPartialRefreshRequest(
            input_ids=input_ids,
            current_cache=stale,
            active_query_positions=(3,),
            candidate_positions=(1, 2),
            singleton_candidate_position=1,
            refresh_unit=FullLayerPathRefresh(),
        )

        # When: the singleton candidate is refreshed.
        replay = StageBPartialRefreshExecutor(model).replay(request)

        # Then: candidate 1 and active query 3 get fresh K/V, attention, FFN, hidden, and age.
        self.assertEqual(replay.refreshed_positions, (1, 3))
        _assert_position_matches(self, replay.layer_path, dense.layer_path, position=1)
        _assert_position_matches(self, replay.layer_path, dense.layer_path, position=3)
        self.assertTrue(torch.equal(replay.layer_path.cache_age[:, 1], torch.zeros(2, dtype=torch.long)))
        self.assertTrue(torch.equal(replay.layer_path.cache_age[:, 3], torch.zeros(2, dtype=torch.long)))

    def test_reuse_leaves_stale_entries_unchanged(self) -> None:
        # Given: candidate 2 is not part of R0 or the singleton refresh.
        from future_utility.stageb_partial_refresh import (
            FullLayerPathRefresh,
            StageBPartialRefreshExecutor,
            StageBPartialRefreshRequest,
        )

        model = _ToyLayerPathModel()
        input_ids = torch.tensor([2, 3, 7, 11], dtype=torch.long)
        dense = model.recompute_full_layer_path(input_ids)
        stale = _stale_cache(dense.layer_path)
        request = StageBPartialRefreshRequest(
            input_ids=input_ids,
            current_cache=stale,
            active_query_positions=(3,),
            candidate_positions=(1, 2),
            singleton_candidate_position=1,
            refresh_unit=FullLayerPathRefresh(),
        )

        # When: the replay refreshes only R0 plus the singleton.
        replay = StageBPartialRefreshExecutor(model).replay(request)

        # Then: candidate 2 is byte-for-byte the stale path.
        _assert_position_matches(self, replay.layer_path, stale, position=2)
        self.assertTrue(torch.equal(replay.layer_path.cache_age[:, 2], stale.cache_age[:, 2]))

    def test_rejects_kv_only_refresh_contract(self) -> None:
        # Given: a caller attempts to refresh only K/V tensors.
        from future_utility.records import RecordSchemaError
        from future_utility.stageb_partial_refresh import KVOnlyRefresh, StageBPartialRefreshRequest

        dense = _ToyLayerPathModel().recompute_full_layer_path(torch.tensor([1, 2], dtype=torch.long))

        # When / Then: the typed boundary rejects an incomplete refresh unit.
        with self.assertRaises(RecordSchemaError) as caught:
            StageBPartialRefreshRequest(
                input_ids=torch.tensor([1, 2], dtype=torch.long),
                current_cache=dense.layer_path,
                active_query_positions=(1,),
                refresh_unit=KVOnlyRefresh(),
            )
        self.assertIn("full layer path", str(caught.exception))

    def test_rejects_invalid_refresh_positions(self) -> None:
        # Given: a singleton candidate outside the current sequence.
        from future_utility.records import RecordSchemaError
        from future_utility.stageb_partial_refresh import (
            FullLayerPathRefresh,
            StageBPartialRefreshExecutor,
            StageBPartialRefreshRequest,
        )

        model = _ToyLayerPathModel()
        input_ids = torch.tensor([1, 2], dtype=torch.long)
        dense = model.recompute_full_layer_path(input_ids)
        request = StageBPartialRefreshRequest(
            input_ids=input_ids,
            current_cache=dense.layer_path,
            active_query_positions=(1,),
            candidate_positions=(3,),
            singleton_candidate_position=3,
            refresh_unit=FullLayerPathRefresh(),
        )

        # When / Then: replay fails before touching the cache.
        with self.assertRaises(RecordSchemaError) as caught:
            StageBPartialRefreshExecutor(model).replay(request)
        self.assertIn("positions", str(caught.exception))


class _ToyLayerPathModel:
    def recompute_full_layer_path(
        self,
        input_ids: torch.Tensor,
    ) -> "StageBLayerPathReplay":
        from future_utility.stageb_partial_refresh import StageBLayerPathCache, StageBLayerPathReplay

        tokens = input_ids.to(dtype=torch.float32)
        positions = torch.arange(input_ids.numel(), dtype=torch.float32)
        hidden_in = torch.stack((tokens, tokens + positions), dim=-1)
        key_states: list[torch.Tensor] = []
        value_states: list[torch.Tensor] = []
        attention_outputs: list[torch.Tensor] = []
        ffn_outputs: list[torch.Tensor] = []
        hidden_states: list[torch.Tensor] = []
        for layer_idx in range(2):
            layer_offset = float(layer_idx + 1)
            key = hidden_in + layer_offset
            value = hidden_in + layer_offset * 2.0
            attention = key * 0.25 + value * 0.75
            ffn = attention.square() * 0.1 + layer_offset
            hidden = hidden_in + attention + ffn
            key_states.append(key)
            value_states.append(value)
            attention_outputs.append(attention)
            ffn_outputs.append(ffn)
            hidden_states.append(hidden)
            hidden_in = hidden
        layer_path = StageBLayerPathCache(
            key_states=torch.stack(key_states),
            value_states=torch.stack(value_states),
            attention_outputs=torch.stack(attention_outputs),
            ffn_outputs=torch.stack(ffn_outputs),
            hidden_states=torch.stack(hidden_states),
            cache_age=torch.zeros((2, input_ids.numel()), dtype=torch.long),
        )
        return StageBLayerPathReplay(
            logits=self.logits_from_layer_path(layer_path),
            layer_path=layer_path,
        )

    def logits_from_layer_path(self, layer_path: "StageBLayerPathCache") -> torch.Tensor:
        final_hidden = layer_path.hidden_states[-1]
        projection = torch.tensor(
            [[0.5, -0.25, 0.75], [0.1, 0.4, -0.2]],
            dtype=final_hidden.dtype,
            device=final_hidden.device,
        )
        return final_hidden @ projection


def _stale_cache(cache: "StageBLayerPathCache") -> "StageBLayerPathCache":
    from future_utility.stageb_partial_refresh import StageBLayerPathCache

    return StageBLayerPathCache(
        key_states=cache.key_states - 100.0,
        value_states=cache.value_states - 200.0,
        attention_outputs=cache.attention_outputs - 300.0,
        ffn_outputs=cache.ffn_outputs - 400.0,
        hidden_states=cache.hidden_states - 500.0,
        cache_age=torch.full_like(cache.cache_age, 9),
    )


def _assert_position_matches(
    test_case: unittest.TestCase,
    actual: "StageBLayerPathCache",
    expected: "StageBLayerPathCache",
    *,
    position: int,
) -> None:
    for actual_tensor, expected_tensor in (
        (actual.key_states, expected.key_states),
        (actual.value_states, expected.value_states),
        (actual.attention_outputs, expected.attention_outputs),
        (actual.ffn_outputs, expected.ffn_outputs),
        (actual.hidden_states, expected.hidden_states),
    ):
        torch.testing.assert_close(actual_tensor[:, position], expected_tensor[:, position])
    test_case.assertTrue(torch.equal(actual.cache_age[:, position], expected.cache_age[:, position]))


if __name__ == "__main__":
    unittest.main()
