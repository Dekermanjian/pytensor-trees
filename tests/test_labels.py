"""Check the functions that find distinct labels, and check that no step of a fit sorts Python objects row by row.

Class labels, group labels, and categories go through the same functions. Their results must be those of NumPy's unique
and searchsorted for every type of label. No test here compiles a graph.
"""

import numpy as np
import pytest

from pytensor_trees import GPBoostRegressor
from pytensor_trees._early_stopping import (
    encode_validation_targets,
    split_validation_rows,
)
from pytensor_trees._labels import (
    drop_repeated_labels,
    label_positions,
    unique_labels,
)
from pytensor_trees._validation import check_features, check_groups, check_targets
from pytensor_trees.boosting._losses import encode_boosting_targets
from pytensor_trees.hist._categories import check_training_features

N_ROWS = 5000


class CountedLabel(str):
    """A string that counts how often labels are compared, which shows how many of them were sorted."""

    comparisons = 0

    def __lt__(self, other):
        """Count the comparison, and compare the strings."""
        CountedLabel.comparisons += 1
        return str.__lt__(self, other)


@pytest.fixture
def counted():
    """Return the codes of N_ROWS rows, and their labels as Python objects that count their comparisons.

    Returns
    -------
    codes : int array of shape (N_ROWS,)
        The position of each row's label among the five sorted labels.
    labels : object array of shape (N_ROWS,)
        The labels.
    """
    codes = np.random.default_rng(0).integers(0, 5, N_ROWS)
    codes[:5] = np.arange(5)
    names = np.array([CountedLabel(f"name {q}") for q in range(5)], dtype=object)
    CountedLabel.comparisons = 0
    return codes, names[codes]


def assert_few_comparisons():
    """Check that only a few labels were compared since the fixture counted ran.

    Sorting the labels of all rows takes tens of thousands of comparisons, while a few sorts of five labels take less
    than a hundred.
    """
    assert 0 < CountedLabel.comparisons < 200


@pytest.mark.parametrize(
    "names",
    [
        [f"name {i}" for i in range(12)],
        [-3, 0, 1, 2, 5, 8, 13],
        [0.5, 1.25, 7.0, 9.5],
        [False, True],
        np.arange("2024-01-01", "2024-01-09", dtype="datetime64[D]").tolist(),
    ],
    ids=["strings", "integers", "floats", "booleans", "dates"],
)
@pytest.mark.parametrize("as_objects", [False, True])
def test_results_are_those_of_numpy(names, as_objects):
    """The distinct labels, the codes, and the positions are NumPy's, for Python objects and for other arrays."""
    labels = np.array(names, dtype=object if as_objects else None)
    if labels.dtype.kind == "O" and not as_objects:
        labels = labels.astype("datetime64[D]")
    rng = np.random.default_rng(1)
    # The first label is left out of the training rows, so that some new labels are unknown.
    rows, new = (
        labels[rng.integers(low, len(labels), size)]
        for low, size in ((1, 300), (0, 80))
    )
    known, codes = unique_labels(rows)
    expected_known, expected_codes = np.unique(rows, return_inverse=True)
    np.testing.assert_array_equal(known, expected_known)
    assert known.dtype == expected_known.dtype
    np.testing.assert_array_equal(codes, expected_codes)

    positions = label_positions(new, known)
    assert positions.dtype == "int64"
    np.testing.assert_array_equal(positions < 0, ~np.isin(new, known.tolist()))
    np.testing.assert_array_equal(known[positions[positions >= 0]], new[positions >= 0])
    assert label_positions(new[:0], known).shape == (0,)
    # Only an array of Python objects is searched for repeated labels.
    if as_objects:
        assert len(drop_repeated_labels(rows)) == len(known)
    else:
        assert drop_repeated_labels(rows) is rows


def test_categories_are_not_sorted_row_by_row(counted):
    """Finding the categories and the codes compares few labels, both for training rows and for new rows."""
    codes, labels = counted
    X = labels[:, None]
    encoded, categories = check_training_features(X, [0], 255)
    np.testing.assert_array_equal(encoded[:, 0], codes)
    new = X.copy()
    new[:10, 0] = CountedLabel("another name")
    checked = check_features(new, 1, categories=categories)
    np.testing.assert_array_equal(checked[:, 0], [5] * 10 + codes[10:].tolist())
    assert_few_comparisons()


def test_class_labels_are_not_sorted_row_by_row(counted):
    """Checking, encoding, and splitting class labels compares few of them, and gives the results of the codes."""
    codes, labels = counted
    y = check_targets(labels, N_ROWS, "classification")
    assert y is labels
    Y, classes, loss = encode_boosting_targets(y, "classification")
    np.testing.assert_array_equal(Y, np.eye(5)[codes])
    assert (classes.tolist(), loss) == ([f"name {q}" for q in range(5)], "multinomial")
    np.testing.assert_array_equal(encode_validation_targets(y[:50], classes), Y[:50])

    # The same random numbers choose the same rows for strings and for codes.
    parts = split_validation_rows(np.random.default_rng(3), N_ROWS, 0.2, y)
    expected = split_validation_rows(np.random.default_rng(3), N_ROWS, 0.2, codes)
    for rows, expected_rows in zip(parts, expected):
        np.testing.assert_array_equal(rows, expected_rows)
    assert_few_comparisons()


def test_group_labels_are_not_sorted_row_by_row(counted):
    """Checking and encoding group labels compares few of them, also when some groups are new."""
    codes, labels = counted
    groups, index = unique_labels(check_groups(labels, N_ROWS))
    np.testing.assert_array_equal(index, codes)

    model = GPBoostRegressor()
    model.groups_ = groups
    new = labels.copy()
    new[:7] = CountedLabel("another name")
    index, known = model._group_index(new, N_ROWS)
    np.testing.assert_array_equal(known, np.arange(N_ROWS) >= 7)
    np.testing.assert_array_equal(index, np.where(known, codes, 0))
    assert_few_comparisons()


def test_labels_that_cannot_be_used_raise():
    """A list cannot be a label, and the message names the input."""
    labels = np.empty(2, dtype=object)
    labels[:] = [["a", "list"], ["b"]]
    with pytest.raises(ValueError, match="y holds values that cannot be labels"):
        check_targets(labels, 2, "classification")
    with pytest.raises(ValueError, match="groups holds values that cannot be labels"):
        check_groups(labels, 2)
