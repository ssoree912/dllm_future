from __future__ import annotations

from dataclasses import dataclass

from .records import RecordSchemaError
from .stageb_refresh_contracts import StageBRefreshDecisionArtifact
from .stageb_refresh_proxy import ProxyFeatureKind, assert_deployable_scheduler_proxy


@dataclass(frozen=True, slots=True)
class StageBDeploymentProxySelection:
    feature: ProxyFeatureKind
    source: str


def select_deployable_scheduler_proxy(
    artifact: StageBRefreshDecisionArtifact,
) -> StageBDeploymentProxySelection:
    raw_feature = str(
        artifact.scheduler_metadata.get(
            "deployment_proxy_feature",
            artifact.proxy_metadata.get("deployment_feature", ""),
        )
    )
    try:
        feature = ProxyFeatureKind(raw_feature)
    except ValueError as exc:
        raise RecordSchemaError(
            "deployment scheduler proxy",
            "known proxy feature",
            raw_feature or "missing",
        ) from exc
    assert_deployable_scheduler_proxy(feature)
    return StageBDeploymentProxySelection(feature=feature, source=artifact.refresh_value_source)
