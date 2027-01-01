"""Tree-based models built with PyTensor.

Each family of models lives in its own subpackage. The subpackage tree holds single decision trees, and the subpackage
forest holds random forests, which reuse the graph-building code in tree. The subpackage boosting holds gradient-boosted
trees, which reuse the weighted trees of forest. The subpackage xgb holds XGBoost-style boosted trees, which reuse the
split statistics of tree, the losses and the prediction graph of boosting, and the handling of categorical features of
hist. The subpackage hist holds histogram gradient boosting with leaf-wise trees, like scikit-learn's, which reuses the
histograms of tree and the losses of boosting. The subpackage gpboost holds models in the style of GPBoost (Gaussian
process boosting), which add a random effect for each group to the trees of hist. Future families are meant to get
subpackages of their own in the same way.
"""

from .boosting import GradientBoostingClassifier, GradientBoostingRegressor
from .forest import RandomForestClassifier, RandomForestRegressor
from .gpboost import GPBoostRegressor
from .hist import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from .tree import DecisionTreeClassifier, DecisionTreeRegressor
from .xgb import XGBClassifier, XGBRegressor

__all__ = [
    "DecisionTreeClassifier",
    "DecisionTreeRegressor",
    "GPBoostRegressor",
    "GradientBoostingClassifier",
    "GradientBoostingRegressor",
    "HistGradientBoostingClassifier",
    "HistGradientBoostingRegressor",
    "RandomForestClassifier",
    "RandomForestRegressor",
    "XGBClassifier",
    "XGBRegressor",
]
