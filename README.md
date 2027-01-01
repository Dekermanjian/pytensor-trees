# pytensor-trees

pytensor-trees provides tree-based machine learning models built with [PyTensor](https://github.com/pymc-devs/pytensor), a Python library that compiles mathematical expressions into fast code. It includes decision trees, random forests, and several kinds of gradient boosting. The estimators follow the style of scikit-learn: you create one, call `fit`, and then call `predict` or `predict_proba`.

## Installation

The package needs Python 3.13 or later. It is not published on the Python Package Index (PyPI) yet, so you install it from a clone of this repository with [uv](https://docs.astral.sh/uv/).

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

The first call to `fit` takes longer than later calls, because it compiles the model.

## Available models

| Model | Estimators | Modeled on |
| --- | --- | --- |
| Decision trees | `DecisionTreeRegressor`, `DecisionTreeClassifier` | scikit-learn |
| Random forests | `RandomForestRegressor`, `RandomForestClassifier` | scikit-learn |
| Gradient boosting | `GradientBoostingRegressor`, `GradientBoostingClassifier` | scikit-learn |
| Extreme gradient boosting | `XGBRegressor`, `XGBClassifier` | XGBoost |
| Histogram gradient boosting | `HistGradientBoostingRegressor`, `HistGradientBoostingClassifier` | scikit-learn |
| Boosting with group effects | `GPBoostRegressor` | GPBoost |

The regressors use squared error, and the boosting classifiers use log loss. The tests compare the scikit-learn and XGBoost style models with the originals, and they check `GPBoostRegressor` against a separate NumPy version of its algorithm.

The histogram gradient boosting estimators and `GPBoostRegressor` also support monotonic constraints, which make predictions only rise or only fall with a feature, and interaction constraints, which limit the features that may be combined.

### Categorical features

A categorical feature holds labels whose order means nothing, such as a city or a product type. The histogram gradient boosting estimators, `GPBoostRegressor`, `XGBRegressor`, and `XGBClassifier` can use such features directly. List them in `categorical_features`, either by their column numbers or with one boolean per column.

```python
from pytensor_trees import HistGradientBoostingRegressor

# Columns 0 and 2 hold the city and the building type of each home as strings. The other columns hold numbers.
model = HistGradientBoostingRegressor(categorical_features=[0, 2])
model.fit(X_train, y_train)
predictions = model.predict(X_test)
print(model.categories_[0])  # These are the cities that the model has seen.
```

The categories may be strings or numbers. To mix strings and numbers, pass a table, a list of rows, or a NumPy array with `dtype=object`. A split sends a set of categories to one side and all other categories to the other side, so the model never treats the labels as ordered numbers.

A feature can have at most `max_bins` categories. The other rules depend on the estimator.

The histogram gradient boosting estimators and `GPBoostRegressor` follow scikit-learn:

- A category needs about 10 rows in a node before a split can single it out. Smaller categories stay together with the larger part of the categories.
- A category that the training data does not have, such as a new city, follows the side with more training rows.
- A categorical feature cannot have a monotonic constraint.

`XGBRegressor` and `XGBClassifier` follow XGBoost's histogram method:

- They need the binned split search, so set `max_bins` as well, for example `XGBRegressor(max_bins=256, categorical_features=[0, 2])`.
- A feature with fewer than `max_cat_to_onehot` categories, which is 4 by default, is split by separating one category from the others.
- For any other feature, one side of a split must receive fewer than `max_cat_threshold` categories, which is 64 by default.
- There is no smallest number of rows for a category. With many small categories, a smaller `max_cat_threshold`, a larger `reg_lambda`, or a larger `min_child_weight` limits overfitting.
- A category that the training data does not have goes to the left side of the split.

For `GPBoostRegressor`, a label with many categories and few rows in each, such as a store or a patient, usually belongs in `groups` instead.

### Grouped data

`GPBoostRegressor` is for data whose rows come in groups, such as several measurements of each patient, store, or customer. It combines boosted trees, which learn from the features, with an estimated effect for each group.

```python
from pytensor_trees import GPBoostRegressor

model = GPBoostRegressor(learning_rate=0.05, max_iter=200)
model.fit(X_train, y_train, groups=store_train)
predictions, std = model.predict(X_test, groups=store_test, return_std=True)
```

Rows from a group that the model has not seen are predicted from the features alone. The model can overfit when `max_iter` is too large, so choose this setting with held-out rows, or let early stopping choose it.

### Early stopping

Every boosting estimator can stop the training when the loss on validation rows, which no tree is fitted to, stops improving. You can then set the number of trees generously, and the fit ends when more trees no longer help. Early stopping is off by default.

```python
from pytensor_trees import HistGradientBoostingRegressor, XGBRegressor

# This model holds out 10% of the training rows for validation.
model = HistGradientBoostingRegressor(max_iter=1000, early_stopping=True)
model.fit(X_train, y_train)
print(model.n_iter_, model.validation_loss_)

# This model uses your own validation rows.
model = XGBRegressor(n_estimators=1000, early_stopping_rounds=10)
model.fit(X_train, y_train, eval_set=[(X_val, y_val)])
print(model.best_iteration_, model.validation_score_)
```

The settings and the stopping rule of each estimator follow the library that it is modeled on.

| Estimators | Setting that turns it on | Validation rows | Trees that the model keeps |
| --- | --- | --- | --- |
| `GradientBoostingRegressor`, `GradientBoostingClassifier` | `n_iter_no_change=10` | `X_val` and `y_val` in `fit`, or a held-out share | All trees that were fitted |
| `HistGradientBoostingRegressor`, `HistGradientBoostingClassifier` | `early_stopping=True` or `"auto"` | `X_val` and `y_val` in `fit`, or a held-out share | All trees that were fitted |
| `XGBRegressor`, `XGBClassifier` | `early_stopping_rounds=10` | `eval_set` in `fit` | The trees up to the best round |
| `GPBoostRegressor` | `early_stopping=True` or `"auto"` | `X_val`, `y_val`, and `groups_val` in `fit`, or a held-out share | The trees up to the best iteration |

## Examples

- [Random forest](examples/random_forest_example.ipynb) compares the random forest classifier with scikit-learn's.
- [Gradient boosting](examples/gradient_boosting_example.ipynb) compares the gradient boosting classifier with scikit-learn's.
- [Extreme gradient boosting](examples/extreme_gradient_boosting_example.ipynb) compares `XGBClassifier` with XGBoost's classifier.
- [Credit card fraud](examples/credit_card_fraud_example.ipynb) walks through a full workflow on data where only a few rows are frauds.
- [Histogram gradient boosting](examples/histogram_gradient_boosting.ipynb) compares the histogram gradient boosting classifier with scikit-learn's.
- [House prices with group effects](examples/gpboost_example.ipynb) uses `GPBoostRegressor` to model house sales grouped by zip code.

## Current limits

- Missing values and infinite values are not supported. `fit` and the prediction methods raise an error when the data contains them, or when it contains text where numbers are needed.
- The decision trees, the random forests, and the classic gradient boosting estimators do not support categorical features. They need numbers in every column.
- Early stopping always uses the loss of the model or its default metric, and other metrics are not supported.
- `GPBoostRegressor` supports one grouping variable and targets with normally distributed noise.

## Development

Run the tests with `uv run pytest`, or use `uv run pytest -n auto --dist loadfile` to run the test files in parallel. The first run takes several minutes, because it compiles every model. Later runs reuse the compiled code and are much faster.

## Roadmap

The finished steps come first, and the open steps follow in the order in which they are planned.

- [x] **Decision trees** work for regression and classification.
- [x] **Random forests** work for regression and classification.
- [x] **Classic gradient boosting** works in the style of scikit-learn.
- [x] **Extreme gradient boosting** works in the style of XGBoost.
- [x] **Histogram gradient boosting** works, including monotonic and interaction constraints.
- [x] **Boosting with group effects** works for one grouping variable.
- [x] **Input checks** give clear errors for invalid data in every estimator.
- [x] **Early stopping** ends training when the loss on held-out rows stops improving, in every boosting estimator.
- [x] **Categorical features** work in the histogram gradient boosting estimators, in `GPBoostRegressor`, and in the extreme gradient boosting estimators.
- [ ] **Missing feature values** will be handled by the trees.
- [ ] **Tree uncertainty** will be included in the standard deviations that `GPBoostRegressor` returns.
- [ ] **Random slopes for GPBoost** will let the effect of a feature differ between groups.
- [ ] **Binary targets for GPBoost** will add a classifier with group effects.
- [ ] **Gaussian processes for GPBoost** will model effects that vary smoothly over space or time.
- [ ] **Other GPBoost features** will include several grouping variables and count targets.
- [ ] **LightGBM-style boosting** will follow LightGBM (Light Gradient Boosting Machine).

## License

pytensor-trees is released under the Apache License, Version 2.0. The full text is in the [LICENSE](LICENSE) file.
