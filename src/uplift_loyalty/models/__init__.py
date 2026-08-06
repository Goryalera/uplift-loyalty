from __future__ import annotations

from uplift_loyalty.models.baseline import PropensityTargetingModel, RandomTargetingModel
from uplift_loyalty.models.meta import SLearner, TLearner, XLearner
from uplift_loyalty.models.transformed import TransformedOutcomeModel


def get_model_registry(required_only: bool = False):
    registry = {
        "random": RandomTargetingModel,
        "propensity": PropensityTargetingModel,
        "s_learner": SLearner,
        "t_learner": TLearner,
        "x_learner": XLearner,
        "transformed_outcome": TransformedOutcomeModel,
    }
    if not required_only:
        from uplift_loyalty.models.dr import DRLearnerModel
        from uplift_loyalty.models.trees import UpliftTreeModel

        registry.update({"dr_learner": DRLearnerModel, "uplift_tree": UpliftTreeModel})
    return registry
