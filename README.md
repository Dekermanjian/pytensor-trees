# pytensor-trees

pytensor-trees implements tree-based machine learning models as [PyTensor](https://github.com/pymc-devs/pytensor) graphs. Each model is fitted by a single compiled function, and its estimators follow the interface of scikit-learn: you create an estimator, call `fit`, and then call `predict` or `predict_proba`. Each model is tested tree by tree against the scikit-learn or XGBoost model it copies.

## Available models

| Estimator | Matches |
| --- | --- |
| `DecisionTreeRegressor` | scikit-learn's `DecisionTreeRegressor` |
| `DecisionTreeClassifier` | scikit-learn's `DecisionTreeClassifier` |
| `RandomForestRegressor` | scikit-learn's `RandomForestRegressor` |
| `RandomForestClassifier` | scikit-learn's `RandomForestClassifier` |
| `GradientBoostingRegressor` | scikit-learn's `GradientBoostingRegressor` with squared error |
| `GradientBoostingClassifier` | scikit-learn's `GradientBoostingClassifier` with log loss |
| `XGBRegressor` | XGBoost's `XGBRegressor` with `tree_method="exact"` and squared error |
| `XGBClassifier` | XGBoost's `XGBClassifier` with `tree_method="exact"` and log loss |
| `HistGradientBoostingRegressor` | scikit-learn's `HistGradientBoostingRegressor` with squared error |
| `HistGradientBoostingClassifier` | scikit-learn's `HistGradientBoostingClassifier` with log loss |

Every estimator accepts the setting `max_bins`. When it is set, the split search groups each feature's values into at most that many bins, which is the histogram method that XGBoost (Extreme Gradient Boosting) and LightGBM (Light Gradient Boosting Machine) use. The histogram gradient boosting estimators always use bins, with at most 255 bins per feature by default, and they choose the bins in the same way as scikit-learn.

The histogram gradient boosting estimators also accept scikit-learn's constraint settings. The setting `monotonic_cst` holds `1`, `-1`, or `0` for each feature. With `1`, the predictions can only rise or stay the same as that feature grows while the other features stay fixed. With `-1`, they can only fall or stay the same, and `0` sets no constraint. The setting `interaction_cst` lists groups of feature indices. Two features may appear on the same path from the root to a leaf only when one group contains both of them, and the shortcuts `"no_interactions"` and `"pairwise"` are also accepted. Both settings follow scikit-learn's rules, so the trees match scikit-learn's. The one exception is a split whose true gain is 0, which happens when a monotonic constraint clips both children to the same value. Rounding can decide such a split differently in the two libraries. The split does not change its own tree's predictions, but it uses up one of the tree's leaves, so later trees can differ. Constraints that clip many leaf values make this more likely. The two models are then still fits of the same algorithm, with similar test scores, but they no longer match to the last digit. Unlike scikit-learn, `monotonic_cst` does not accept a dict of feature names, because the estimators do not keep feature names.

```python
from pytensor_trees import HistGradientBoostingRegressor

# The predictions rise with feature 0 and fall with feature 2. Features 0 and 1 may share a path, and so may
# features 2 and 3, but no path mixes the two pairs.
model = HistGradientBoostingRegressor(
    monotonic_cst=[1, 0, -1, 0],
    interaction_cst=[[0, 1], [2, 3]],
)
```

## Installation

The package needs Python 3.12 or later. It is not published on the Python Package Index (PyPI) yet, so you install it from a clone of this repository with [uv](https://docs.astral.sh/uv/).

```bash
git clone <repository-url>
cd pytensor-trees
uv sync
```

## Quick start

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from pytensor_trees import RandomForestClassifier

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

forest = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=0)
forest.fit(X_train, y_train)
probabilities = forest.predict_proba(X_test)
```

The notebook [examples/random_forest_example.ipynb](examples/random_forest_example.ipynb) shows a longer example. It compares the forest with scikit-learn's forest on the same data. The notebook [examples/gradient_boosting_example.ipynb](examples/gradient_boosting_example.ipynb) does the same for `GradientBoostingClassifier`. The notebook [examples/extreme_gradient_boosting_example.ipynb](examples/extreme_gradient_boosting_example.ipynb) compares `XGBClassifier` with XGBoost's classifier and also shows the effect of the regularization setting `gamma`. The notebook [examples/credit_card_fraud_example.ipynb](examples/credit_card_fraud_example.ipynb) fits `XGBClassifier` to the Kaggle credit card fraud dataset, which has 284,807 transactions and only 492 frauds. It walks through a full workflow on this unbalanced data: splitting off validation and test rows, finding and fixing oversized leaf values with `reg_lambda`, reading feature importance, and choosing a decision threshold. The notebook [examples/histogram_gradient_boosting.ipynb](examples/histogram_gradient_boosting.ipynb) compares `HistGradientBoostingClassifier` with scikit-learn's classifier. It also shows how the bins are chosen and how the trees grow leaf by leaf, and it shows that changing a setting does not compile the graph again.

## How it works

The shape of a PyTensor graph is fixed before the graph runs, but a usual decision tree's shape depends on the data. Each tree is therefore grown as a complete binary tree, one level at a time, up to `max_depth` levels. A node that has nothing to gain from splitting keeps all of its rows in one child. A random forest runs this tree-fitting graph once for each tree with `pytensor.scan`. Its random choices are drawn in NumPy and passed into the graph as ordinary inputs, so the graph itself is deterministic. Gradient boosting fits its stages one after another, because each stage needs the predictions of the stages before it. Its graph therefore loops over the stages with `pytensor.scan` and carries the predictions from one step of the loop to the next. Each stage grows its trees with the random forest's weighted tree, fitted to the negative gradient of the loss, and gives each leaf the value of one Newton step, as scikit-learn does. The XGBoost-style models use the same loops. Their trees add up each row's gradient and second derivative with the decision tree's split statistics, score every split with XGBoost's regularized gain, prune the weak splits, and give each leaf XGBoost's regularized value. The histogram gradient boosting models grow their trees leaf by leaf instead of level by level, as scikit-learn does. At each step, they split the leaf whose best split has the largest gain, until a tree has `max_leaf_nodes` leaves. Such a tree has no fixed shape, so each tree gets `2 * max_leaf_nodes - 1` node slots, which is the number of nodes of a tree with that many leaves, and a third `pytensor.scan` loop fills one pair of slots per step. Each step reads only the rows of the leaf that it splits. The loop keeps the rows of every leaf together in one block of an ordering of the rows, builds the histogram of the smaller child from that child's rows, and gets the larger child's histogram by subtracting the smaller one from the parent's, as scikit-learn does. The loop also carries the bounds that monotonic constraints put on each slot's children and the interaction groups that still apply to each slot, so the constraints need no extra passes over the rows. The loop's number of steps is an input of the compiled function, so these models never compile again when a setting changes.

The current version has four limits. The level-wise models fix the tree depth when the graph is compiled. Missing values and categorical features are not supported. Apart from the setting `min_child_weight` of the XGBoost-style models and the setting `min_samples_leaf` of the histogram gradient boosting models, there are no minimum leaf size settings. The histogram gradient boosting models never stop early, which matches scikit-learn's `early_stopping=False`.

## Development

Run the tests with `uv run pytest`. The tests need scikit-learn and XGBoost, which `uv sync` installs as part of the development dependencies. Most of the test time goes to compiling the model graphs, and PyTensor keeps the compiled code in `~/.pytensor`, so the first run on a machine takes several minutes and later runs take about a minute. To run the test files in parallel, one worker process per CPU core, use `uv run pytest -n auto --dist loadfile`, as the continuous integration (CI) workflow does. The option `--dist loadfile` keeps all the tests of a file on one worker, so that the estimators that those tests share compile each graph only once.

## Roadmap

Each step below builds on the code of the steps before it, and each new model will be tested tree by tree against the library it copies. The steps are listed from easiest to hardest.

- [x] **Decision trees.** Regression and classification trees work and match scikit-learn.
- [x] **Random forests.** Forests with bootstrap samples and random feature subsets work and match scikit-learn.
- [x] **Binned split search.** Binning is available for both trees and forests through the `max_bins` setting.
- [x] **Classic gradient boosting.** Gradient boosting with squared error and log loss, subsamples, and random feature subsets works and matches scikit-learn's `GradientBoostingRegressor` and `GradientBoostingClassifier`.
- [x] **XGBoost-style boosting.** Boosting with XGBoost's regularized gains and leaf values, `gamma` pruning, `min_child_weight`, row samples, and random features at each node works and matches XGBoost's (Extreme Gradient Boosting) exact method.
- [x] **Histogram gradient boosting.** Boosting with scikit-learn's bins, leaf-wise trees, `max_leaf_nodes`, `min_samples_leaf`, `l2_regularization`, random features at each split, and monotonic and interaction constraints works and matches scikit-learn's `HistGradientBoostingRegressor` and `HistGradientBoostingClassifier`.
- [ ] **LightGBM-style boosting.** This step will match LightGBM (Light Gradient Boosting Machine).

## License

pytensor-trees is released under the Apache License, Version 2.0. The full text is in the [LICENSE](LICENSE) file.
