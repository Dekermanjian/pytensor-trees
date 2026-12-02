"""Tree-based models built with PyTensor.

Each family of models lives in its own subpackage. The subpackage tree holds single decision trees, and the
subpackage forest holds random forests, which reuse the graph-building code in tree. The subpackage boosting holds
gradient-boosted trees, which reuse the weighted trees of forest. The subpackage xgb holds XGBoost-style boosted
trees, which reuse the split statistics of tree and the losses and the prediction graph of boosting. Future families
are meant to get subpackages of their own in the same way.
"""

from .boosting import GradientBoostingClassifier, GradientBoostingRegressor
from .forest import RandomForestClassifier, RandomForestRegressor
from .tree import DecisionTreeClassifier, DecisionTreeRegressor
from .xgb import XGBClassifier, XGBRegressor

__all__ = [
    "DecisionTreeClassifier",
    "DecisionTreeRegressor",
    "GradientBoostingClassifier",
    "GradientBoostingRegressor",
    "RandomForestClassifier",
    "RandomForestRegressor",
    "XGBClassifier",
    "XGBRegressor",
]
