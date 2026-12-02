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

Every estimator accepts the setting `max_bins`. When it is set, the split search groups each feature's values into at most that many bins, which is the histogram method that XGBoost (Extreme Gradient Boosting) and LightGBM (Light Gradient Boosting Machine) use.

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

The notebook [examples/random_forest_example.ipynb](examples/random_forest_example.ipynb) shows a longer example. It compares the forest with scikit-learn's forest on the same data. The notebook [examples/gradient_boosting_example.ipynb](examples/gradient_boosting_example.ipynb) does the same for `GradientBoostingClassifier`. The notebook [examples/extreme_gradient_boosting_example.ipynb](examples/extreme_gradient_boosting_example.ipynb) compares `XGBClassifier` with XGBoost's classifier and also shows the effect of the regularization setting `gamma`. The notebook [examples/credit_card_fraud_example.ipynb](examples/credit_card_fraud_example.ipynb) fits `XGBClassifier` to the Kaggle credit card fraud dataset, which has 284,807 transactions and only 492 frauds. It walks through a full workflow on this unbalanced data: splitting off validation and test rows, finding and fixing oversized leaf values with `reg_lambda`, reading feature importance, and choosing a decision threshold.

## How it works

The shape of a PyTensor graph is fixed before the graph runs, but a usual decision tree's shape depends on the data. Each tree is therefore grown as a complete binary tree, one level at a time, up to `max_depth` levels. A node that has nothing to gain from splitting keeps all of its rows in one child. A random forest runs this tree-fitting graph once for each tree with `pytensor.scan`. Its random choices are drawn in NumPy and passed into the graph as ordinary inputs, so the graph itself is deterministic. Gradient boosting fits its stages one after another, because each stage needs the predictions of the stages before it. Its graph therefore loops over the stages with `pytensor.scan` and carries the predictions from one step of the loop to the next. Each stage grows its trees with the random forest's weighted tree, fitted to the negative gradient of the loss, and gives each leaf the value of one Newton step, as scikit-learn does. The XGBoost-style models use the same loops. Their trees add up each row's gradient and second derivative with the decision tree's split statistics, score every split with XGBoost's regularized gain, prune the weak splits, and give each leaf XGBoost's regularized value.

The current version has three limits. The tree depth is fixed when the graph is compiled. Missing values are not supported. Apart from the setting `min_child_weight` of the XGBoost-style models, there are no minimum leaf size settings.

## Development

Run the tests with `uv run pytest`. The tests need scikit-learn and XGBoost, which `uv sync` installs as part of the development dependencies.

## Roadmap

Each step below builds on the code of the steps before it, and each new model will be tested tree by tree against the library it copies. The steps are listed from easiest to hardest.

- [x] **Decision trees.** Regression and classification trees work and match scikit-learn.
- [x] **Random forests.** Forests with bootstrap samples and random feature subsets work and match scikit-learn.
- [x] **Binned split search.** Binning is available for both trees and forests through the `max_bins` setting.
- [x] **Classic gradient boosting.** Gradient boosting with squared error and log loss, subsamples, and random feature subsets works and matches scikit-learn's `GradientBoostingRegressor` and `GradientBoostingClassifier`.
- [x] **XGBoost-style boosting.** Boosting with XGBoost's regularized gains and leaf values, `gamma` pruning, `min_child_weight`, row samples, and random features at each node works and matches XGBoost's (Extreme Gradient Boosting) exact method.
- [ ] **Histogram gradient boosting.** This step will match scikit-learn's `HistGradientBoostingRegressor` and `HistGradientBoostingClassifier`.
- [ ] **LightGBM-style boosting.** This step will match LightGBM (Light Gradient Boosting Machine).

## License

pytensor-trees is released under the Apache License, Version 2.0. The full text is in the [LICENSE](LICENSE) file.
