"""Histogram gradient boosting with leaf-wise trees, like scikit-learn's, inside one fixed-shape PyTensor graph."""

from ._classes import HistGradientBoostingClassifier, HistGradientBoostingRegressor

__all__ = ["HistGradientBoostingClassifier", "HistGradientBoostingRegressor"]
