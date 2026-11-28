"""Gradient-boosted trees whose stages are fitted one after another inside one fixed-shape PyTensor graph."""

from ._classes import GradientBoostingClassifier, GradientBoostingRegressor

__all__ = ["GradientBoostingClassifier", "GradientBoostingRegressor"]
