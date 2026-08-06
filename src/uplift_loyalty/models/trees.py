from __future__ import annotations

from uplift_loyalty.models.base import OptionalDependencyMissing


class UpliftTreeModel:
    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        try:
            import causalml  # noqa: F401
        except ImportError as exc:
            raise OptionalDependencyMissing("Install optional dependency group `causal`.") from exc
