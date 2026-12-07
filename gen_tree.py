"""gen_tree.py -- COL774 Assignment 4.1, Part (a): standard axis-aligned decision tree.

Grows a tree until every leaf is pure, following the assignment's construction and
tie-breaking rules, and writes it as a pre-order CSV.

Usage:
    python3 gen_tree.py -m <num_features> -i <input.csv> -impurity <Gini|Entropy> -o <out_tree.csv>
"""

import argparse
import os
import sys

# The course requires a single process with no threads. numpy's BLAS would otherwise
# start one worker thread per core, and pyarrow (which pandas loads when it is
# installed) a memory-allocator thread, so both are switched off before importing.
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_variable] = "1"
os.environ["JE_ARROW_MALLOC_CONF"] = "background_thread:false"

import numpy as np
import pandas as pd

GAIN_TIE_TOLERANCE = 1e-12
MAX_BLOCK_ELEMENTS = 1 << 22  # caps the temporary arrays used to score a large node
HEADER = "node_id,is_leaf,feature_idx,threshold_val,left_child_id,right_child_id,num_nodes"


def gini(p):
    q = 1.0 - p
    return 1.0 - p * p - q * q


def entropy(p):
    """Binary entropy in bits, with 0 * log2(0) defined as 0."""
    q = 1.0 - p
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -p * np.log2(p) - q * np.log2(q)
    return np.where((p > 0.0) & (q > 0.0), h, 0.0)


IMPURITY = {"gini": gini, "entropy": entropy}


def midpoint(below, above):
    """(below + above) / 2, halving first only when the sum would overflow."""
    with np.errstate(over="ignore"):
        middle = (below + above) / 2.0
    return middle if np.isfinite(middle) else below / 2.0 + above / 2.0


def best_split(x_by_feature, y, order, ones, impurity):
    """Pick the split of one impure node.

    order[j] lists the node's rows sorted by feature j, and ones is the number of
    class-1 rows. Returns (feature, threshold, rows going left), or None when the
    rows have no candidate threshold because their features are all identical.
    """
    m, n = order.shape
    n_left = np.arange(1, n, dtype=np.float64)  # position k splits off the first k+1 rows
    n_right = n - n_left
    weight_left = n_left / n
    weight_right = n_right / n
    parent = float(impurity(np.float64(ones / n)))

    def gains(first, last):
        rows = order[first:last]
        values = x_by_feature[np.arange(first, last)[:, None], rows]
        left_ones = np.cumsum(y[rows], axis=1)[:, :-1]
        gain = (
            parent
            - weight_left * impurity(left_ones / n_left)
            - weight_right * impurity((ones - left_ones) / n_right)
        )
        gain[values[:, 1:] == values[:, :-1]] = -np.inf  # not between distinct values
        return gain

    block = max(1, MAX_BLOCK_ELEMENTS // n)
    feature_best = np.empty(m)
    for first in range(0, m, block):
        last = min(first + block, m)
        gain = gains(first, last)
        feature_best[first:last] = gain.max(axis=1)

    highest = feature_best.max()
    if highest == -np.inf:
        return None

    # The tie window is measured from the best gain over ALL pairs, so it can only be
    # applied once every feature has been scored; a running comparison would drift.
    tied = highest - GAIN_TIE_TOLERANCE
    feature = int(np.argmax(feature_best >= tied))  # lowest tied feature
    row = gain[feature - first] if feature >= first else gains(feature, feature + 1)[0]
    position = int(np.argmax(row >= tied))  # thresholds ascend, so this is the lowest

    below = x_by_feature[feature, order[feature, position]]
    above = x_by_feature[feature, order[feature, position + 1]]
    threshold = midpoint(below, above)
    if threshold >= above:  # adjacent floats: rounding must not send `above` left
        threshold = below
    return feature, float(threshold), position + 1


def build_tree(X, y, impurity):
    """Grow the tree depth-first, so nodes are created in pre-order.

    Each feature is sorted once. A split then partitions those sorted lists, keeping
    them sorted, and an explicit stack means depth is never limited by recursion.
    Returns one list per column: feature, value, left child, right child (-1 when
    the node is a leaf, whose value is its class).
    """
    n_rows, m = X.shape
    feature_of, value_of, left_of, right_of = [], [], [], []
    if n_rows == 0:
        return [-1], [0], [-1], [-1]

    x_by_feature = np.ascontiguousarray(X.T)
    goes_left = np.zeros(n_rows, dtype=bool)
    stack = [(np.argsort(x_by_feature, axis=1, kind="stable"), -1)]

    while stack:
        order, parent = stack.pop()
        node = len(feature_of)
        if parent >= 0:
            right_of[parent] = node

        n = order.shape[1]
        ones = int(y[order[0]].sum())
        split = best_split(x_by_feature, y, order, ones, impurity) if 0 < ones < n else None

        if split is None:
            # Normally a pure node. An impure one here has identical rows with different
            # labels and can never be split, so it takes the majority (a tie gives 0).
            feature_of.append(-1)
            value_of.append(1 if 2 * ones > n else 0)
            left_of.append(-1)
            right_of.append(-1)
            continue

        feature, threshold, n_left = split
        feature_of.append(feature)
        value_of.append(threshold)
        left_of.append(node + 1)  # the left child is always the next node in pre-order
        right_of.append(-1)  # filled in when the right child is reached

        left_rows = order[feature, :n_left]
        goes_left[left_rows] = True
        in_left = goes_left[order]
        goes_left[left_rows] = False

        stack.append((order[~in_left].reshape(m, n - n_left), node))
        stack.append((order[in_left].reshape(m, n_left), -1))

    return feature_of, value_of, left_of, right_of


def write_tree(path, feature_of, value_of, left_of, right_of):
    n_nodes = len(feature_of)
    size = [1] * n_nodes
    for node in range(n_nodes - 1, -1, -1):  # children always have larger ids
        if feature_of[node] >= 0:
            size[node] = 1 + size[left_of[node]] + size[right_of[node]]

    lines = [HEADER]
    for node in range(n_nodes):
        if feature_of[node] < 0:
            lines.append(f"{node},1,-1,{value_of[node]},-1,-1,1")
        else:
            lines.append(
                f"{node},0,{feature_of[node]},{value_of[node]!r},"
                f"{left_of[node]},{right_of[node]},{size[node]}"
            )

    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "w") as out:
        out.write("\n".join(lines) + "\n")


def load_dataset(path, m):
    data = pd.read_csv(path, float_precision="round_trip")
    if data.shape[1] != m + 1:
        sys.exit(f"{path}: expected {m} feature columns and a label, got {data.shape[1]} columns")
    X = data.iloc[:, :m].to_numpy(dtype=np.float64)
    labels = data.iloc[:, m].to_numpy(dtype=np.float64)
    if not np.isfinite(X).all():
        sys.exit(f"{path}: feature values must be finite numbers")
    if not np.isin(labels, (0.0, 1.0)).all():
        sys.exit(f"{path}: labels must be 0 or 1")
    return X, labels.astype(np.int64)


def main():
    parser = argparse.ArgumentParser(description="Train a decision tree until all leaves are pure.")
    parser.add_argument("-m", type=int, required=True, help="number of features")
    parser.add_argument("-i", required=True, help="training CSV")
    parser.add_argument("-impurity", type=str.lower, required=True, choices=sorted(IMPURITY), help="Gini or Entropy")
    parser.add_argument("-o", required=True, help="output tree CSV")
    args = parser.parse_args()

    X, y = load_dataset(args.i, args.m)
    write_tree(args.o, *build_tree(X, y, IMPURITY[args.impurity]))


if __name__ == "__main__":
    main()
