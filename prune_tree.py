"""prune_tree.py -- COL774 Assignment 4.1, Part (b): bottom-up post-pruning.

Makes one pass from the leaves to the root, replacing a subtree with a single leaf
whenever that leaf makes no more mistakes on the validation data reaching the node.

Usage:
    python3 prune_tree.py -m <num_features> -t <tree.csv> -v <val.csv> -o <out_tree.csv>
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

COLUMNS = [
    "node_id",
    "is_leaf",
    "feature_idx",
    "threshold_val",
    "left_child_id",
    "right_child_id",
    "num_nodes",
]
INT_COLUMNS = [c for c in COLUMNS if c != "threshold_val"]


def check_tree(path, m, ids, is_leaf, feature, value, left, right, sizes):
    """Stop unless the rows are one complete tree in pre-order, as predict.py requires.

    Pruning relies on this: it visits ids in order, trusting parents to precede children.
    """
    n_nodes = len(ids)
    size = [1] * n_nodes  # the true subtree sizes, worked out from the child links

    def reject(node, problem):
        sys.exit(f"{path}: node {node}: {problem}")

    for node in range(n_nodes - 1, -1, -1):  # children first, so their sizes are known
        if ids[node] != node:
            reject(node, f"node_id is {ids[node]}, expected {node}")
        if is_leaf[node] == 1:
            if (feature[node], left[node], right[node], sizes[node]) != (-1, -1, -1, 1):
                reject(node, "a leaf needs feature_idx = left_child_id = right_child_id = -1 and num_nodes = 1")
            if value[node] not in (0.0, 1.0):
                reject(node, "a leaf must store its class (0 or 1) in threshold_val")
        elif is_leaf[node] == 0:
            if not 0 <= feature[node] < m:
                reject(node, f"feature_idx {feature[node]} is not in 0..{m - 1}")
            if not np.isfinite(value[node]):
                reject(node, "threshold_val must be a finite number")
            first = node + 1
            second = first + size[first] if first < n_nodes else n_nodes
            if second >= n_nodes or left[node] != first or right[node] != second:
                reject(node, "children must be the next row and the row after the left subtree")
            size[node] = 1 + size[first] + size[second]
            if sizes[node] != size[node]:
                reject(node, f"num_nodes is {sizes[node]}, the subtree has {size[node]} nodes")
        else:
            reject(node, "is_leaf must be 0 or 1")
    if size[0] != n_nodes:
        sys.exit(f"{path}: the root's subtree has {size[0]} nodes but the file has {n_nodes} rows")


def load_tree(path, m):
    """Return one list per column: feature (-1 at a leaf), value, left child, right child.

    A node's value is its threshold, or its class at a leaf.
    """
    tree = pd.read_csv(path, float_precision="round_trip")
    if list(tree.columns) != COLUMNS or tree.empty:
        sys.exit(f"{path}: not a tree CSV")
    if not all(pd.api.types.is_integer_dtype(tree[c]) for c in INT_COLUMNS):
        sys.exit(f"{path}: columns {INT_COLUMNS} must contain integers only")

    feature = tree.feature_idx.tolist()
    left, right = tree.left_child_id.tolist(), tree.right_child_id.tolist()
    value = pd.to_numeric(tree.threshold_val, errors="coerce").astype(float).tolist()
    check_tree(path, m, tree.node_id.tolist(), tree.is_leaf.tolist(), feature, value, left, right, tree.num_nodes.tolist())
    return feature, [v if f >= 0 else int(v) for f, v in zip(feature, value)], left, right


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


def count_reaching(feature, value, left, right, X, y):
    """Count the validation examples of each class that reach every node."""
    n_nodes = len(feature)
    zeros, ones = [0] * n_nodes, [0] * n_nodes
    x_by_feature = np.ascontiguousarray(X.T)
    reaching = [None] * n_nodes
    reaching[0] = np.arange(len(y))

    for node in range(n_nodes):  # pre-order ids: a parent always comes before its children
        rows = reaching[node]
        reaching[node] = None
        if rows is None or rows.size == 0:
            continue
        ones[node] = int(y[rows].sum())
        zeros[node] = rows.size - ones[node]
        if feature[node] >= 0:
            goes_left = x_by_feature[feature[node], rows] <= value[node]
            reaching[left[node]] = rows[goes_left]
            reaching[right[node]] = rows[~goes_left]
    return zeros, ones


def prune(feature, value, left, right, zeros, ones):
    """Collapse subtrees in place, turning the node into a leaf (feature -1)."""
    mistakes = [0] * len(feature)
    for node in range(len(feature) - 1, -1, -1):  # reverse pre-order visits children first
        if feature[node] < 0:
            mistakes[node] = ones[node] if value[node] == 0 else zeros[node]
            continue

        as_subtree = mistakes[left[node]] + mistakes[right[node]]
        as_leaf = min(zeros[node], ones[node])
        if as_leaf <= as_subtree:
            feature[node] = -1
            value[node] = 1 if ones[node] > zeros[node] else 0  # a tie or no examples gives 0
            mistakes[node] = as_leaf
        else:
            mistakes[node] = as_subtree


def write_tree(path, feature, value, left, right):
    """Write the nodes still reachable from the root, with fresh ids and subtree sizes."""
    kept, new_left, new_right = [], [], []
    stack = [(0, -1)]
    while stack:
        node, parent = stack.pop()
        new_id = len(kept)
        if parent >= 0:
            new_right[parent] = new_id
        kept.append(node)
        new_right.append(-1)
        if feature[node] < 0:
            new_left.append(-1)
        else:
            new_left.append(new_id + 1)  # the left child is always the next node in pre-order
            stack.append((right[node], new_id))
            stack.append((left[node], -1))

    size = [1] * len(kept)
    for new_id in range(len(kept) - 1, -1, -1):  # children always have larger ids
        if new_left[new_id] >= 0:
            size[new_id] = 1 + size[new_left[new_id]] + size[new_right[new_id]]

    lines = [",".join(COLUMNS)]
    for new_id, node in enumerate(kept):
        if feature[node] < 0:
            lines.append(f"{new_id},1,-1,{value[node]},-1,-1,1")
        else:
            lines.append(
                f"{new_id},0,{feature[node]},{value[node]!r},"
                f"{new_left[new_id]},{new_right[new_id]},{size[new_id]}"
            )

    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "w") as out:
        out.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Prune a decision tree using validation data.")
    parser.add_argument("-m", type=int, required=True, help="number of features")
    parser.add_argument("-t", required=True, help="tree CSV to prune")
    parser.add_argument("-v", required=True, help="validation CSV")
    parser.add_argument("-o", required=True, help="output tree CSV")
    args = parser.parse_args()

    feature, value, left, right = load_tree(args.t, args.m)
    X, y = load_dataset(args.v, args.m)
    zeros, ones = count_reaching(feature, value, left, right, X, y)
    prune(feature, value, left, right, zeros, ones)
    write_tree(args.o, feature, value, left, right)


if __name__ == "__main__":
    main()
