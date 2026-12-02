"""XGBoost-style boosted trees with regularized leaf values and split gains, inside one fixed-shape PyTensor graph."""

from ._classes import XGBClassifier, XGBRegressor

__all__ = ["XGBClassifier", "XGBRegressor"]
