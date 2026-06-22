from __future__ import annotations

import hashlib

from .stageb_refresh_contracts import StageBRefreshDecisionArtifact


def forced_refresh_positions(record: StageBRefreshDecisionArtifact) -> tuple[int, ...]:
    return tuple(sorted({*record.base_refresh_set, *record.active_query_positions}))


def stable_score(
    record: StageBRefreshDecisionArtifact,
    seed: int,
    position: int,
) -> float:
    digest = hashlib.sha256(f"{record.sample_id}:{record.decision_step}:{seed}:{position}".encode()).digest()
    return float(digest[0]) / 255.0
