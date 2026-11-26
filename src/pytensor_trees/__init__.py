"""Tree-based models built with PyTensor.

Each family of models lives in its own subpackage. The subpackage tree holds single decision trees, and the
subpackage forest holds random forests, which reuse the graph-building code in tree. Future families, such as
gradient-boosted trees, are meant to get subpackages of their own in the same way.
"""

from .forest import RandomForestClassifier, RandomForestRegressor
from .tree import DecisionTreeClassifier, DecisionTreeRegressor

__all__ = [
    "DecisionTreeClassifier",
    "DecisionTreeRegressor",
    "RandomForestClassifier",
    "RandomForestRegressor",
]
