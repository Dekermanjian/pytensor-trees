"""Check the grouped split search of the subpackage tree against direct computations in NumPy.

The grouped split search keeps the rows of every feature ordered by node, and by the feature's value within each node,
so that each node holds one block of positions. The XGBoost-style boosting of the subpackage xgb uses it, and
test_xgb.py checks the resulting trees against XGBoost. The tests below check each function on its own, on small random
inputs with tied values, rows of weight 0, and empty nodes, by comparing it with a direct loop or a stable sort.

Each function is compiled once per number of nodes with symbolic inputs, and then called for every random case, so
that the tests do not compile a new graph for every case.
"""

import functools

import numpy as np
import pytensor
import pytensor.tensor as pt

from pytensor_trees.tree._splitter import (
    block_maxima,
    grouped_left_right_statistics,
    grouped_valid_gaps,
    node_blocks,
    regroup_sorted_order,
)

N_CASES = 40


def random_level(rng, n_nodes):
    """Return random features with ties, each row's node with some empty nodes, and the grouped order of the level."""
    n, n_features = int(rng.integers(2, 30)), int(rng.integers(1, 4))
    X = rng.integers(0, 5, size=(n, n_features)).astype("float64")
    # Some nodes are left out, so that they are empty.
    used = rng.choice(n_nodes, size=max(1, n_nodes // 2 + 1), replace=False)
    node = rng.choice(used, size=n)
    order = np.argsort(X, axis=0, kind="stable")
    grouped = np.stack(
        [
            order[:, f][np.argsort(node[order[:, f]], kind="stable")]
            for f in range(n_features)
        ],
        axis=1,
    )
    return X, node, grouped


@functools.cache
def compiled(n_nodes):
    """Compile every grouped function for one number of nodes, with symbolic inputs."""
    grouped, node, child = (
        pt.lmatrix("grouped"),
        pt.lvector("node"),
        pt.lvector("child"),
    )
    weight, Y, X_grouped, score = (
        pt.vector("weight"),
        pt.matrix("Y"),
        pt.matrix("X_grouped"),
        pt.matrix("score"),
    )
    node_at, starts, ends = node_blocks(grouped, node, n_nodes)
    statistics = grouped_left_right_statistics(
        grouped, node_at, starts, ends, weight, Y
    )
    return {
        "blocks": pytensor.function([grouped, node], [node_at, starts, ends]),
        "statistics": pytensor.function([grouped, node, weight, Y], list(statistics)),
        "valid": pytensor.function(
            [X_grouped, node_at], grouped_valid_gaps(X_grouped, node_at)
        ),
        "maxima": pytensor.function(
            [score, starts, ends], list(block_maxima(score, starts, ends, n_nodes))
        ),
        "regroup": pytensor.function(
            [grouped, node, child],
            regroup_sorted_order(grouped, node_at, starts, child, 2 * n_nodes),
        ),
    }


def test_node_blocks_and_statistics_match_direct_sums():
    """Each position's left and right sums are the weighted sums over its node's block before and after it."""
    rng = np.random.default_rng(0)
    for _ in range(N_CASES):
        n_nodes = int(2 ** rng.integers(0, 4))
        X, node, grouped = random_level(rng, n_nodes)
        weight = (rng.random(len(X)) < 0.7).astype("float64")
        Y = rng.normal(size=(len(X), 2))
        functions = compiled(n_nodes)

        node_at, starts, ends = functions["blocks"](grouped, node)
        counts = np.bincount(node, minlength=n_nodes)
        np.testing.assert_array_equal(ends - starts, counts)
        np.testing.assert_array_equal(starts, np.cumsum(counts) - counts)
        np.testing.assert_array_equal(node_at, node[grouped[:, 0]])

        count_left, sum_left, count_right, sum_right, node_sums = functions[
            "statistics"
        ](grouped, node, weight, Y)
        for f in range(X.shape[1]):
            for i in range(len(X)):
                k = node_at[i]
                before = grouped[starts[k] : i + 1, f]
                after = grouped[i + 1 : ends[k], f]
                np.testing.assert_allclose(
                    count_left[i, f], weight[before].sum(), atol=1e-12
                )
                np.testing.assert_allclose(
                    count_right[i, f], weight[after].sum(), atol=1e-12
                )
                np.testing.assert_allclose(
                    sum_left[i, f], weight[before] @ Y[before], atol=1e-12
                )
                np.testing.assert_allclose(
                    sum_right[i, f], weight[after] @ Y[after], atol=1e-12
                )
        for k in range(n_nodes):
            rows = node == k
            np.testing.assert_allclose(node_sums[k], weight[rows] @ Y[rows], atol=1e-12)


def test_grouped_valid_gaps_match_a_direct_loop():
    """A gap is valid between two different values of the same node."""
    rng = np.random.default_rng(1)
    for _ in range(N_CASES):
        X, node, grouped = random_level(rng, 4)
        X_grouped = np.take_along_axis(X, grouped, axis=0)
        node_at = node[grouped[:, 0]]
        valid_gap = compiled(4)["valid"](X_grouped, node_at)
        expected = np.zeros_like(valid_gap)
        for i in range(len(X) - 1):
            expected[i] = (node_at[i] == node_at[i + 1]) & (
                X_grouped[i] < X_grouped[i + 1]
            )
        np.testing.assert_array_equal(valid_gap, expected)


def test_block_maxima_find_the_first_best_position_of_each_block():
    """Each node's best score and its first position come from its own block, and empty nodes get -inf."""
    rng = np.random.default_rng(2)
    n_nodes = 4
    for _ in range(N_CASES):
        X, node, grouped = random_level(rng, n_nodes)
        _, starts, ends = compiled(n_nodes)["blocks"](grouped, node)
        # Rounded scores create ties, and some scores are -inf, as for splits that are not allowed.
        score = np.round(rng.normal(size=X.shape), 1)
        score[rng.random(X.shape) < 0.3] = -np.inf
        best_score, best_position = compiled(n_nodes)["maxima"](score, starts, ends)
        for k in range(n_nodes):
            for f in range(X.shape[1]):
                if starts[k] == ends[k]:
                    assert best_score[k, f] == -np.inf
                    assert 0 <= best_position[k, f] < len(X)
                    continue
                block = score[starts[k] : ends[k], f]
                assert best_score[k, f] == block.max()
                assert best_position[k, f] == starts[k] + np.argmax(block)


def test_regroup_sorted_order_equals_a_stable_sort_by_child():
    """The next level's grouped order is every column stably sorted by child."""
    rng = np.random.default_rng(3)
    for _ in range(N_CASES):
        n_nodes = int(2 ** rng.integers(0, 4))
        X, node, grouped = random_level(rng, n_nodes)
        child = 2 * node + rng.integers(0, 2, size=len(X))
        grouped_next = compiled(n_nodes)["regroup"](grouped, node, child)
        expected = np.stack(
            [
                grouped[:, f][np.argsort(child[grouped[:, f]], kind="stable")]
                for f in range(X.shape[1])
            ],
            axis=1,
        )
        np.testing.assert_array_equal(grouped_next, expected)
