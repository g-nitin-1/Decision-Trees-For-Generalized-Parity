"""advanced_tree.py -- COL774 Assignment 4.1, Part (c): compact axis-aligned trees for parity-like data.

A tree is scored by (test errors + nodes) / n_test, so every node costs as much as a test
error. Greedy induction cannot see the structure of a checkerboard: the split that matters
can have no gain of its own, while a decoy feature does. This script searches whole trees
instead of judging splits one at a time:

  1. Exact dynamic programming over the cells of a grid of nested cuts finds the tree that
     minimises nodes + s * training errors, where s is the assumed n_test / n_train. A split
     with no immediate gain is found because only complete trees are compared.
  2. When there are too many features to search deeply, the search is repeated on just the
     features a shallower search used, plus those that best explain the errors it left.
  3. Greedy induction with a cross-validated penalty covers data that has no such grid.
  4. K-fold estimates of the real metric choose between these trees and a single leaf.
  5. The leaders are rewritten as smaller trees computing exactly the same function.

A valid tree is on disk from the start and is replaced as better ones are found, and the
search stops itself at TIME_BUDGET_SECONDS, because the assignment states no time limit.

Usage:
    python3 advanced_tree.py -m <num_features> -i <input.csv> -impurity <Gini|Entropy> -o <out_tree.csv>
"""

import argparse
import os
import signal
import sys
import time

# The course requires a single process with no threads. numpy's BLAS would otherwise
# start one worker thread per core, and pyarrow (which pandas loads when it is
# installed) a memory-allocator thread, so both are switched off before importing.
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_variable] = "1"
os.environ["JE_ARROW_MALLOC_CONF"] = "background_thread:false"

import numpy as np
import pandas as pd

TIME_BUDGET_SECONDS = 240.0  # each instance may take 10 minutes; this leaves a wide margin
COMPACTION_SECONDS = 30.0
TEST_TO_TRAIN_RATIO = 0.25  # the script never sees n_test; this matches the generator's defaults

MAX_FOLDS = 5
ERROR_WEIGHT_FACTORS = (1.0, 0.5, 0.25)  # searching with errors weighted less guards against overfitting
GREEDY_PENALTIES = tuple(2.0**k for k in range(-9, 3))

MAX_TABLE_BYTES = 1.0e9  # counts, totals, pattern links and solving arrays of one cell table
INSTANT_WORK = 2e8  # searches this small run directly, without deepening towards them
MAX_PREFIX_ENTRIES = 2e7  # above this, interval indices are recomputed rather than stored

SCREENED_FEATURES = 16  # features kept when a wide search is repeated more deeply
MAX_SCREENED_FEATURES = 24
SCREENING_ROUNDS = 2
SCREENED_WORK = 6e9
SCREENING_SECONDS = 10.0

COMPACTED_LEADERS = 3
MOST_COMPACTION_SAVES = 0.3  # of a tree's nodes; a leader further behind than this cannot win
MAX_COMPACTION_GRID = 1 << 20

MAX_BLOCK_ELEMENTS = 1 << 22  # caps the temporary arrays used to score a large node
GAIN_TIE_TOLERANCE = 1e-12
HEADER = "node_id,is_leaf,feature_idx,threshold_val,left_child_id,right_child_id,num_nodes"

START = time.time()


class OutOfTime(Exception):
    pass


def raise_out_of_time(signum, frame):
    raise OutOfTime


# ----------------------------------------------------------------------------------------
# Trees: parallel lists in pre-order. feature is -1 at a leaf, whose value is its class.
# ----------------------------------------------------------------------------------------


class Tree:
    def __init__(self, feature, value, left, right):
        self.feature, self.value, self.left, self.right = feature, value, left, right

    @classmethod
    def leaf(cls, label):
        return cls([-1], [label], [-1], [-1])

    def __len__(self):
        return len(self.feature)

    def sizes(self):
        """The number of nodes in the subtree of every node."""
        size = [1] * len(self)
        for node in range(len(self) - 1, -1, -1):  # children always have larger ids
            if self.feature[node] >= 0:
                size[node] = 1 + size[self.left[node]] + size[self.right[node]]
        return size

    def leaf_rows(self, X):
        """The rows of X reaching each leaf."""
        found = []
        stack = [(0, np.arange(len(X)))]
        while stack:
            node, rows = stack.pop()
            if self.feature[node] < 0:
                found.append(rows)
            elif rows.size:
                goes_left = X[rows, self.feature[node]] <= self.value[node]
                stack.append((self.left[node], rows[goes_left]))
                stack.append((self.right[node], rows[~goes_left]))
        return found


class TreeBuilder:
    """Collects nodes in pre-order. The left child is always the next node, and each
    right child reports its id to its parent when it is reached."""

    def __init__(self):
        self.feature, self.value, self.left, self.right = [], [], [], []

    def add_leaf(self, label, parent=-1):
        node = len(self.feature)
        if parent >= 0:
            self.right[parent] = node
        self.feature.append(-1)
        self.value.append(label)
        self.left.append(-1)
        self.right.append(-1)
        return node

    def add_split(self, feature, threshold, parent=-1):
        node = self.add_leaf(threshold, parent)
        self.feature[node] = feature
        self.left[node] = node + 1
        return node

    def tree(self):
        return Tree(self.feature, self.value, self.left, self.right)


def write_tree(path, tree):
    """Write atomically, so an interrupted run still leaves the last complete tree."""
    size = tree.sizes()
    lines = [HEADER]
    for node in range(len(tree)):
        if tree.feature[node] < 0:
            lines.append(f"{node},1,-1,{tree.value[node]},-1,-1,1")
        else:
            lines.append(
                f"{node},0,{tree.feature[node]},{tree.value[node]!r},"
                f"{tree.left[node]},{tree.right[node]},{size[node]}"
            )
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    temporary = path + ".tmp"
    with open(temporary, "w") as out:
        out.write("\n".join(lines) + "\n")
    os.replace(temporary, path)


# ----------------------------------------------------------------------------------------
# Greedy induction with a cross-validated penalty
# ----------------------------------------------------------------------------------------


def gini(p):
    q = 1.0 - p
    return 1.0 - p * p - q * q


def entropy(p):
    q = 1.0 - p
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -p * np.log2(p) - q * np.log2(q)
    return np.where((p > 0.0) & (q > 0.0), h, 0.0)


IMPURITY = {"gini": gini, "entropy": entropy}


def midpoint(below, above):
    """(below + above) / 2, halving first only when the sum would overflow."""
    with np.errstate(over="ignore"):
        middle = (below + above) / 2.0
    return np.where(np.isfinite(middle), middle, below / 2.0 + above / 2.0)


def best_split(x_by_feature, y, order, ones, impurity):
    """The highest-gain split of a node; order[j] lists its rows sorted by feature j."""
    m, n = order.shape
    n_left = np.arange(1, n, dtype=np.float64)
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
    tied = highest - GAIN_TIE_TOLERANCE
    feature = int(np.argmax(feature_best >= tied))
    row = gain[feature - first] if feature >= first else gains(feature, feature + 1)[0]
    position = int(np.argmax(row >= tied))

    below = x_by_feature[feature, order[feature, position]]
    above = x_by_feature[feature, order[feature, position + 1]]
    threshold = midpoint(below, above)
    if threshold >= above:  # adjacent floats, or a missing value stored as +inf
        threshold = below
    return feature, float(threshold), position + 1


def grow_tree(X, y, impurity):
    """Grow until pure; returns the tree and each node's class counts."""
    builder = TreeBuilder()
    zeros, ones_of = [], []
    x_by_feature = np.ascontiguousarray(X.T)
    m = x_by_feature.shape[0]
    goes_left = np.zeros(y.size, dtype=bool)
    stack = [(np.argsort(x_by_feature, axis=1, kind="stable"), -1)]

    while stack:
        order, parent = stack.pop()
        n = order.shape[1]
        ones = int(y[order[0]].sum())
        zeros.append(n - ones)
        ones_of.append(ones)
        split = best_split(x_by_feature, y, order, ones, impurity) if 0 < ones < n else None
        if split is None:
            builder.add_leaf(1 if 2 * ones > n else 0, parent)
            continue

        feature, threshold, n_left = split
        node = builder.add_split(feature, threshold, parent)
        left_rows = order[feature, :n_left]
        goes_left[left_rows] = True
        in_left = goes_left[order]
        goes_left[left_rows] = False
        stack.append((order[~in_left].reshape(m, n - n_left), node))
        stack.append((order[in_left].reshape(m, n_left), -1))

    return builder.tree(), zeros, ones_of


def count_reaching(tree, X, y):
    """Class counts of the rows of X reaching every node."""
    zeros = np.zeros(len(tree), dtype=np.int64)
    ones = np.zeros(len(tree), dtype=np.int64)
    stack = [(0, np.arange(len(y)))]
    while stack:
        node, rows = stack.pop()
        if rows.size == 0:
            continue
        ones[node] = y[rows].sum()
        zeros[node] = rows.size - ones[node]
        if tree.feature[node] >= 0:
            goes_left = X[rows, tree.feature[node]] <= tree.value[node]
            stack.append((tree.left[node], rows[goes_left]))
            stack.append((tree.right[node], rows[~goes_left]))
    return zeros, ones


def penalty_cuts(tree, zeros, ones, penalties):
    """For each penalty, the nodes that become leaves under nodes + penalty * errors pruning."""
    penalties = np.asarray(penalties)
    cost = np.empty((len(tree), penalties.size))
    cut = np.zeros((len(tree), penalties.size), dtype=bool)
    for node in range(len(tree) - 1, -1, -1):
        leaf_cost = 1.0 + penalties * min(zeros[node], ones[node])
        if tree.feature[node] < 0:
            cost[node] = leaf_cost
            continue
        kept = 1.0 + cost[tree.left[node]] + cost[tree.right[node]]
        cut[node] = leaf_cost <= kept
        cost[node] = np.where(cut[node], leaf_cost, kept)
    return cut


def score_penalties(tree, zeros, ones, cut, held_zeros, held_ones):
    """Node count and held-out errors of the pruned tree for every penalty."""
    size = np.ones(cut.shape)
    errors = np.empty(cut.shape)
    for node in range(len(tree) - 1, -1, -1):
        if tree.feature[node] < 0:
            errors[node] = held_ones[node] if tree.value[node] == 0 else held_zeros[node]
            continue
        left, right = tree.left[node], tree.right[node]
        leaf_errors = held_zeros[node] if ones[node] > zeros[node] else held_ones[node]
        size[node] = np.where(cut[node], 1.0, 1.0 + size[left] + size[right])
        errors[node] = np.where(cut[node], leaf_errors, errors[left] + errors[right])
    return size[0], errors[0]


def pruned_tree(tree, zeros, ones, cut):
    """A copy of `tree` with the marked nodes turned into majority leaves."""
    builder = TreeBuilder()
    stack = [(0, -1)]
    while stack:
        node, parent = stack.pop()
        if tree.feature[node] < 0:
            builder.add_leaf(tree.value[node], parent)
        elif cut[node]:
            builder.add_leaf(1 if ones[node] > zeros[node] else 0, parent)
        else:
            new = builder.add_split(tree.feature[node], tree.value[node], parent)
            stack.append((tree.right[node], new))
            stack.append((tree.left[node], -1))
    return builder.tree()


# ----------------------------------------------------------------------------------------
# Exact search over the cells of a grid of nested cuts
# ----------------------------------------------------------------------------------------


class Grid:
    """Nested cuts per feature: level l divides a feature into 2**l intervals.

    codes[j] holds each row's interval at the finest level. A row lies left of a cut when
    x <= cut, the convention of the output tree. levels[j] is the coarsest level that
    already separates all the values of feature j.
    """

    def __init__(self, codes, bits, cut):
        self.codes, self.bits, self.cut = codes, bits, cut
        self.levels = [self.useful_levels(row) for row in codes]

    def useful_levels(self, row):
        distinct = np.unique(row)
        if distinct.size < 2:
            return 0
        for level in range(1, self.bits):
            if np.unique(distinct >> (self.bits - level)).size == distinct.size:
                return level
        return self.bits


def uniform_grid(X, bits):
    """Midpoint cuts of each feature's range, which is [0, 1] for data already inside it."""
    finite = np.isfinite(X)
    low = np.where(finite, X, np.inf).min(axis=0)
    high = np.where(finite, X, -np.inf).max(axis=0)
    empty = low > high  # a column with no finite value at all
    low, high = np.where(empty, 0.0, low), np.where(empty, 0.0, high)
    if low.min() >= 0.0 and high.max() <= 1.0:
        low, high = np.zeros(X.shape[1]), np.ones(X.shape[1])
    half_span = np.where(high > low, high / 2.0 - low / 2.0, 0.5)  # the full span may not fit in a float
    scaled = (np.clip(X, low, high) / 2.0 - low / 2.0) / half_span
    # ceil() - 1 puts a value exactly on a cut into the interval to its left
    codes = np.clip(np.ceil(scaled * 2.0**bits).astype(np.int64) - 1, 0, 2**bits - 1).T.copy()

    def cut(feature, level, prefix):
        share = (2 * prefix + 1) / 2.0 ** (level + 1)
        return float(low[feature] * (1.0 - share) + high[feature] * share)

    return Grid(codes, bits, cut)


def quantile_grid(X, bits):
    """Cuts at the data's own quantiles, for skewed or discrete features."""
    n, m = X.shape
    n_cuts = 2**bits - 1
    edges = np.full((m, n_cuts), np.inf)
    codes = np.zeros((m, n), dtype=np.int64)
    for j in range(m):
        values = np.sort(X[:, j][np.isfinite(X[:, j])])
        boundary = np.flatnonzero(values[1:] != values[:-1]) + 1  # first index right of each gap
        if boundary.size == 0:
            continue
        middles = midpoint(values[boundary - 1], values[boundary])
        targets = (np.arange(1, n_cuts + 1) * values.size) // (n_cuts + 1)
        after = np.clip(np.searchsorted(boundary, targets), 0, boundary.size - 1)
        before = np.maximum(after - 1, 0)
        nearest = np.where(
            np.abs(boundary[before] - targets) <= np.abs(boundary[after] - targets), before, after
        )
        edges[j] = middles[nearest]
        codes[j] = np.searchsorted(edges[j], X[:, j], side="left")

    def cut(feature, level, prefix):
        return float(edges[feature, (2 * prefix + 1) * 2 ** (bits - level - 1) - 1])

    return Grid(codes, bits, cut)


def patterns_per_level(levels, depth):
    """How many ways there are to spend k cuts over the features, for each k up to depth."""
    counts = np.zeros(depth + 1)
    counts[0] = 1.0
    for cap in levels:
        counts = np.convolve(counts, np.ones(cap + 1))[: depth + 1]
    return counts


def search_work(levels, n_rows, n_groups, depth):
    """(time units, bytes) of a search: counting rows, then solving every cell."""
    counts = patterns_per_level(levels, depth)
    per_level = counts * 2.0 ** np.arange(depth + 1)
    cells = float(per_level.sum())
    count_bytes = 2 if n_rows < 32000 else 4  # the counts' integer type, as chosen in CellTable
    memory = (
        float(counts.sum()) * 17 * len(levels)  # each pattern's cuts (1 byte) and links (2 x 8 bytes) per feature
        + cells * (n_groups * count_bytes + 8)  # per-fold counts and the two totals
        + float(per_level.max()) * 48  # arrays used while solving the largest level
    )
    return float(counts.sum()) * (n_rows + 4000.0) + cells * len(levels) * 40.0, memory


class CellTable:
    """Class counts, per fold, of every cell reachable with at most `depth` cuts.

    A pattern says how many cuts each feature has received. Its 2**k cells are numbered by
    concatenating the features' interval indices in feature order, so giving feature j one
    more cut inserts a single bit, at a position that depends only on the pattern.
    """

    def __init__(self, grid, y, fold, n_folds, depth, only=None):
        allowed = range(len(grid.codes)) if only is None else sorted(only)
        self.grid = grid
        self.features = [j for j in allowed if grid.levels[j] > 0]
        self.caps = [grid.levels[j] for j in self.features]
        self.depth = depth
        self.n_groups = 2 * n_folds
        m = len(self.features)
        per_level = patterns_per_level(self.caps, depth).astype(np.int64)
        dtype = np.int16 if y.size < 32000 else np.int32
        self.patterns = [np.zeros((int(c), m), dtype=np.int8) for c in per_level]
        self.counts = [np.zeros((int(c), 1 << k, self.n_groups), dtype=dtype) for k, c in enumerate(per_level)]
        self._count_rows(y, fold)
        self.totals = [
            (c[:, :, 0::2].sum(axis=2, dtype=np.int32), c[:, :, 1::2].sum(axis=2, dtype=np.int32)) for c in self.counts
        ]
        self._link_patterns()

    def _count_rows(self, y, fold):
        grid, n_groups, depth = self.grid, self.n_groups, self.depth
        m = len(self.features)
        group = (fold * 2 + y).astype(np.int64)

        def interval(position, cuts):
            j = self.features[position]
            return (grid.codes[j] >> (grid.bits - cuts)) * n_groups

        stored = None
        if y.size * sum(self.caps) <= MAX_PREFIX_ENTRIES:
            stored = [[None] + [interval(p, c) for c in range(1, cap + 1)] for p, cap in enumerate(self.caps)]
        cursor = [0] * (depth + 1)
        current = np.zeros(m, dtype=np.int8)

        def visit(start, base, level):
            row = cursor[level]
            cursor[level] += 1
            self.patterns[level][row] = current
            self.counts[level][row] = np.bincount(base + group, minlength=n_groups << level).reshape(1 << level, n_groups)
            if level == depth:
                return
            for j in range(start, m):
                for cuts in range(1, min(self.caps[j], depth - level) + 1):
                    current[j] = cuts
                    index = stored[j][cuts] if stored else interval(j, cuts)
                    visit(j + 1, (base << cuts) + index, level + cuts)
                current[j] = 0

        try:
            visit(0, np.zeros(y.size, dtype=np.int64), 0)
        finally:
            visit = None  # the recursive closure refers to itself and to this table: break the cycle so the table is freed at once

    def _link_patterns(self):
        """child[k][p, j] is the pattern reached from p by one more cut on j, or -1."""
        m = len(self.features)
        weights = np.random.default_rng(12345).integers(1, 2**62, size=m, dtype=np.uint64)
        hashes = [(p.astype(np.uint64) * weights).sum(axis=1, dtype=np.uint64) for p in self.patterns]
        caps = np.array(self.caps, dtype=np.int8)
        self.child, self.lower_bits = [], []
        for level in range(self.depth + 1):
            pattern = self.patterns[level]
            self.lower_bits.append(np.cumsum(pattern[:, ::-1], axis=1, dtype=np.int64)[:, ::-1] - pattern)
            child = np.full(pattern.shape, -1, dtype=np.int64)
            if level < self.depth:
                order = np.argsort(hashes[level + 1])
                sorted_hashes = hashes[level + 1][order]
                for j in range(m):
                    rows = np.flatnonzero(pattern[:, j] < caps[j])
                    if rows.size:
                        wanted = hashes[level][rows] + weights[j]
                        found = np.minimum(np.searchsorted(sorted_hashes, wanted), sorted_hashes.size - 1)
                        hit = sorted_hashes[found] == wanted
                        child[rows[hit], j] = order[found[hit]]
            self.child.append(child)

    def class_counts(self, level, held_out):
        zeros, ones = self.totals[level]
        if held_out is None:
            return zeros, ones
        counts = self.counts[level]
        return zeros - counts[:, :, 2 * held_out], ones - counts[:, :, 2 * held_out + 1]

    def solve(self, error_weight, held_out=None):
        """Minimise nodes + error_weight * errors over all trees.

        Returns the chosen split of each cell that splits, per level, and the best cost.
        """
        chosen = [None] * (self.depth + 1)
        below = None
        for level in range(self.depth, -1, -1):
            zeros, ones = self.class_counts(level, held_out)
            errors = np.minimum(zeros, ones)
            cost = 1.0 + error_weight * errors
            if level < self.depth:
                # a split adds at least two nodes, so it can only pay for itself in these cells
                pattern, cell = np.nonzero(errors * error_weight > 2.0)
                best = cost[pattern, cell]
                split = np.full(pattern.size, -1, dtype=np.int64)
                width = 1 << (level + 1)
                for j in range(len(self.features)):
                    child = self.child[level][pattern, j]
                    usable = np.flatnonzero(child >= 0)
                    if usable.size == 0:
                        continue
                    shift = self.lower_bits[level][pattern[usable], j]
                    c = cell[usable]
                    first = ((c >> shift) << (shift + 1)) | (c & ((1 << shift) - 1))
                    offset = child[usable] * width
                    candidate = 1.0 + below[offset + first] + below[offset + (first | (1 << shift))]
                    better = candidate < best[usable] - 1e-9
                    best[usable[better]] = candidate[better]
                    split[usable[better]] = j
                cost[pattern, cell] = best
                keep = split >= 0
                chosen[level] = (pattern[keep] * (1 << level) + cell[keep], split[keep])
            below = cost.ravel()
        return chosen, float(below[0])

    def _split_at(self, chosen, level, pattern, cell):
        if chosen[level] is None:
            return -1
        keys, splits = chosen[level]
        key = pattern * (1 << level) + cell
        i = int(np.searchsorted(keys, key))
        return int(splits[i]) if i < keys.size and keys[i] == key else -1

    def _majority(self, level, pattern, cell, held_out, inherited):
        zeros = int(self.totals[level][0][pattern, cell])
        ones = int(self.totals[level][1][pattern, cell])
        if held_out is not None:
            zeros -= int(self.counts[level][pattern, cell, 2 * held_out])
            ones -= int(self.counts[level][pattern, cell, 2 * held_out + 1])
        if ones == zeros:
            return inherited  # tied or empty: the parent's majority is the better guess
        return 1 if ones > zeros else 0

    def _children(self, level, pattern, cell, j):
        shift = int(self.lower_bits[level][pattern, j])
        first = ((cell >> shift) << (shift + 1)) | (cell & ((1 << shift) - 1))
        return int(self.child[level][pattern, j]), first, first | (1 << shift)

    def features_used(self, chosen):
        """How often a solution splits on each feature."""
        used = {}
        for level in chosen:
            if level is not None:
                for j, count in zip(*np.unique(level[1], return_counts=True)):
                    original = self.features[int(j)]
                    used[original] = used.get(original, 0) + int(count)
        return used

    def score(self, chosen, held_out):
        """Node count and held-out errors of a solution, without building the tree."""
        nodes = errors = 0
        stack = [(0, 0, 0, 0)]
        while stack:
            level, pattern, cell, inherited = stack.pop()
            nodes += 1
            label = self._majority(level, pattern, cell, held_out, inherited)
            j = self._split_at(chosen, level, pattern, cell)
            if j < 0:
                errors += int(self.counts[level][pattern, cell, 2 * held_out + 1 - label])
                continue
            child, first, second = self._children(level, pattern, cell, j)
            stack.append((level + 1, child, first, label))
            stack.append((level + 1, child, second, label))
        return nodes, errors

    def tree(self, chosen, held_out=None):
        builder = TreeBuilder()
        stack = [(0, 0, 0, 0, -1)]
        while stack:
            level, pattern, cell, inherited, parent = stack.pop()
            label = self._majority(level, pattern, cell, held_out, inherited)
            j = self._split_at(chosen, level, pattern, cell)
            if j < 0:
                builder.add_leaf(label, parent)
                continue
            shift = int(self.lower_bits[level][pattern, j])
            cuts_so_far = int(self.patterns[level][pattern, j])
            prefix = (cell >> shift) & ((1 << cuts_so_far) - 1)
            original = self.features[j]
            node = builder.add_split(original, self.grid.cut(original, cuts_so_far, prefix), parent)
            child, first, second = self._children(level, pattern, cell, j)
            stack.append((level + 1, child, second, label, node))
            stack.append((level + 1, child, first, label, -1))
        return builder.tree()


# ----------------------------------------------------------------------------------------
# Compaction: a smaller tree computing exactly the same function
# ----------------------------------------------------------------------------------------


def without_idle_cuts(block):
    """Drop every cut across which the block does not change; returns the block and what was kept."""
    kept = []
    for axis in range(block.ndim):
        if block.shape[axis] > 1:
            others = tuple(a for a in range(block.ndim) if a != axis)
            changes = (np.diff(block, axis=axis) != 0).any(axis=others)
            kept.append(changes)
            if not changes.all():
                block = block.compress(np.concatenate(([True], changes)), axis=axis)
        else:
            kept.append(np.zeros(0, dtype=bool))
    return block, kept


def fewest_nodes(block):
    """Each remaining cut needs its own internal node, and n internal nodes mean 2n + 1 nodes."""
    return 1 + 2 * (sum(block.shape) - block.ndim)


def split_bounds(block):
    """(least possible nodes, axis, position) of every split of a block, best first.

    A half keeps the cuts of the split axis inside it, plus every cut of another axis that
    still changes something inside it, so the bound needs no half to be built.
    """
    active = [a for a in range(block.ndim) if block.shape[a] > 1]
    changes = {b: np.diff(block, axis=b) != 0 for b in active}
    options = []
    for a in active:
        length = block.shape[a]
        lower = np.arange(length - 1)  # cuts of axis a below each position
        upper = lower[::-1].copy()
        for b in active:
            if b == a:
                continue
            others = tuple(x for x in range(block.ndim) if x != a and x != b)
            touched = changes[b].any(axis=others) if others else changes[b]
            if a > b:
                touched = touched.T  # rows: slices of axis a, columns: cuts of axis b
            lower = lower + np.logical_or.accumulate(touched, axis=0)[:-1].sum(axis=1)
            upper = upper + np.logical_or.accumulate(touched[::-1], axis=0)[::-1][1:].sum(axis=1)
        bounds = 3 + 2 * (lower + upper)
        options.extend((int(bound), a, position) for position, bound in enumerate(bounds.tolist(), 1))
    options.sort()
    return options


def tabulate(tree, root, cuts, features):
    """The class of the subtree at `root` in every slot of the grid of its own thresholds."""
    # a threshold itself lies in the slot left of it, and only the top slot needs a new value
    slots = [np.array(c + [np.nextafter(c[-1], np.inf)]) for c in cuts]
    mesh = np.meshgrid(*slots, indexing="ij")
    column = {feature: i for i, feature in enumerate(features)}
    points = np.column_stack([axis.ravel() for axis in mesh])
    labels = np.empty(points.shape[0], dtype=np.uint8)
    stack = [(root, np.arange(points.shape[0]))]
    while stack:
        node, rows = stack.pop()
        if tree.feature[node] < 0:
            labels[rows] = tree.value[node]
        elif rows.size:
            goes_left = points[rows, column[tree.feature[node]]] <= tree.value[node]
            stack.append((tree.left[node], rows[goes_left]))
            stack.append((tree.right[node], rows[~goes_left]))
    return labels.reshape(mesh[0].shape)


def smallest_equivalent(tree, root, limit_seconds):
    """The smallest tree for the subtree at `root` using its own thresholds, or None if out of time.

    Blocks of the function's table are solved by content, so a pattern that recurs across
    the grid is solved only once.
    """
    used = {}
    stack = [root]
    while stack:
        node = stack.pop()
        if tree.feature[node] >= 0:
            used.setdefault(tree.feature[node], set()).add(tree.value[node])
            stack.extend((tree.left[node], tree.right[node]))
    features = sorted(used)
    cuts = [sorted(used[f]) for f in features]
    if float(np.prod([len(c) + 1 for c in cuts], dtype=np.float64)) > MAX_COMPACTION_GRID:
        return None
    labels = tabulate(tree, root, cuts, features)

    memo = {}
    deadline = time.time() + limit_seconds

    def smallest(block):
        """block must be free of idle cuts; returns (nodes, axis, cut position)."""
        key = (block.shape, block.tobytes())
        found = memo.get(key)
        if found is not None:
            return found
        if block.size == 1:
            memo[key] = (1, -1, 0)
            return memo[key]
        if time.time() > deadline:
            raise OutOfTime

        best, best_axis, best_position = 1 << 60, -1, 0
        for bound, axis, position in split_bounds(block):
            if bound >= best:
                break  # sorted by bound, so nothing later can win
            length = block.shape[axis]
            lower = without_idle_cuts(np.take(block, range(position), axis=axis))[0]
            upper = without_idle_cuts(np.take(block, range(position, length), axis=axis))[0]
            size_lower = smallest(lower)[0]
            if 1 + size_lower + fewest_nodes(upper) >= best:
                continue
            size = 1 + size_lower + smallest(upper)[0]
            if size < best:
                best, best_axis, best_position = size, axis, position
        memo[key] = (best, best_axis, best_position)
        return memo[key]

    def surviving(kept, slots):
        return [slot for slot, keep in zip(slots, kept) if keep]

    start, kept = without_idle_cuts(labels)
    try:
        smallest(start)
    except OutOfTime:
        return None
    finally:
        smallest = None  # break the recursive closure's cycle, so the memo is freed with this call

    builder = TreeBuilder()
    stack = [(start, [surviving(k, range(len(c))) for k, c in zip(kept, cuts)], -1)]
    while stack:
        block, axis_cuts, parent = stack.pop()
        _, axis, position = memo[(block.shape, block.tobytes())]
        if axis < 0:
            builder.add_leaf(int(block.flat[0]), parent)
            continue
        node = builder.add_split(features[axis], cuts[axis][axis_cuts[axis][position - 1]], parent)
        halves = []
        ranges = (range(position), range(position, block.shape[axis]))
        sides = (axis_cuts[axis][: position - 1], axis_cuts[axis][position:])
        for part, side in zip(ranges, sides):
            piece, kept_here = without_idle_cuts(np.take(block, part, axis=axis))
            lists = [side if i == axis else c for i, c in enumerate(axis_cuts)]
            halves.append((piece, [surviving(k, c) for k, c in zip(kept_here, lists)]))
        stack.append((halves[1][0], halves[1][1], node))
        stack.append((halves[0][0], halves[0][1], -1))
    return builder.tree()


def with_replacements(tree, replacements):
    """A copy of `tree` with some subtrees swapped for other trees."""
    builder = TreeBuilder()
    stack = [(tree, 0, -1)]
    while stack:
        source, node, parent = stack.pop()
        if source is tree and node in replacements:
            source, node = replacements[node], 0
        if source.feature[node] < 0:
            builder.add_leaf(source.value[node], parent)
        else:
            new = builder.add_split(source.feature[node], source.value[node], parent)
            stack.append((source, source.right[node], new))
            stack.append((source, source.left[node], -1))
    return builder.tree()


def compact(tree, deadline):
    """Shrink subtrees bottom-up: all the small ones first, then ever larger ones while time lasts.

    Most of the saving is local and exact minimisation gets hard quickly with size, so this
    order spends the time where it pays.
    """
    limit = 7
    while len(tree) >= 7 and time.time() < deadline:
        size = tree.sizes()
        replacements = {}
        stack = [0]
        while stack:
            node = stack.pop()
            if tree.feature[node] < 0:
                continue
            if size[node] > limit:
                stack.extend((tree.right[node], tree.left[node]))
            elif size[node] >= 7:
                remaining = deadline - time.time()
                if remaining <= 0:
                    break
                smaller = smallest_equivalent(tree, node, min(remaining, 0.05 + limit / 40.0))
                if smaller is not None and len(smaller) < size[node]:
                    replacements[node] = smaller
        finished = limit >= len(tree)
        if replacements:
            tree = with_replacements(tree, replacements)
        if finished:
            break
        limit = 2 * limit + 1
    return tree


# ----------------------------------------------------------------------------------------
# Producing candidates
# ----------------------------------------------------------------------------------------


class Candidates:
    """Every tree with its K-fold estimate; the best so far is always on disk."""

    def __init__(self, path, leaf):
        self.path = path
        self.trees = []  # (estimate, tree)
        self.best_estimate, self.best_tree = np.inf, leaf
        write_tree(path, leaf)

    def add(self, costs, tree):
        estimate = float(np.mean(costs))
        self.trees.append((estimate, tree))
        if estimate < self.best_estimate - 1e-9 or (
            estimate <= self.best_estimate + 1e-9 and len(tree) < len(self.best_tree)
        ):
            self.best_estimate, self.best_tree = estimate, tree
            write_tree(self.path, tree)


def make_folds(y, n_folds):
    """Stratified folds, so a small dataset keeps its class balance in each."""
    rng = np.random.default_rng(0)
    fold = np.empty(y.size, dtype=np.int64)
    for label in (0, 1):
        rows = np.flatnonzero(y == label)
        rng.shuffle(rows)
        fold[rows] = (np.arange(rows.size) + label) % n_folds
    return fold


def majority_label(y):
    return 1 if 2 * int(y.sum()) > y.size else 0


def leaf_costs(y, fold, n_folds, n_test):
    costs = []
    for f in range(n_folds):
        label = majority_label(y[fold != f])
        costs.append(1.0 + np.mean(y[fold == f] != label) * n_test)
    return costs


def fit_greedy(X, y, fold, n_folds, n_test, impurity, candidates, fallback):
    """Choose the penalty on held-out rows, then prune the tree grown on all rows.

    The full tree comes first: on very large data it may be all there is time for.
    """
    tree, zeros, ones = grow_tree(X, y, impurity)
    weight = n_test / y.size
    fallback.append(pruned_tree(tree, zeros, ones, penalty_cuts(tree, zeros, ones, (weight,))[:, 0]))
    write_tree(candidates.path, fallback[0])  # better than a leaf if the run is cut off from outside

    costs = []
    for f in range(n_folds):
        train_rows, held = fold != f, fold == f
        part, part_zeros, part_ones = grow_tree(X[train_rows], y[train_rows], impurity)
        cut = penalty_cuts(part, part_zeros, part_ones, GREEDY_PENALTIES)
        held_zeros, held_ones = count_reaching(part, X[held], y[held])
        sizes, errors = score_penalties(part, part_zeros, part_ones, cut, held_zeros, held_ones)
        costs.append(sizes + errors / held.sum() * n_test)
    costs = np.array(costs)
    best = int(np.argmin(costs.sum(axis=0)))
    cut = penalty_cuts(tree, zeros, ones, (GREEDY_PENALTIES[best],))
    candidates.add(costs[:, best], pruned_tree(tree, zeros, ones, cut[:, 0]))


def fit_grid(grid, y, fold, n_folds, n_test, depth, limit, candidates):
    """Search one grid: all fold solutions share a single table of counts."""
    table = CellTable(grid, y, fold, n_folds, depth)
    trees = {}
    for factor in ERROR_WEIGHT_FACTORS:
        chosen, cost = table.solve(n_test / y.size * factor)
        trees[factor] = table.tree(chosen)
        if factor == ERROR_WEIGHT_FACTORS[0]:
            best_cost, solved = cost, len(trees[factor]) == cost  # no training errors left

    costs = {factor: [] for factor in ERROR_WEIGHT_FACTORS}
    for f in range(n_folds):
        held = int((fold == f).sum())
        weight = n_test / (y.size - held)
        for factor in ERROR_WEIGHT_FACTORS:
            nodes, errors = table.score(table.solve(weight * factor, held_out=f)[0], f)
            costs[factor].append(nodes + errors / held * n_test)
        if time.time() > limit:
            break
    for factor in ERROR_WEIGHT_FACTORS:
        candidates.add(costs[factor], trees[factor])
    return table, best_cost, solved


def screened_features(table, weight, held_out):
    """The features used by the solutions on these training rows, most used first."""
    used = {}
    for factor in ERROR_WEIGHT_FACTORS:
        for j, count in table.features_used(table.solve(weight * factor, held_out=held_out)[0]).items():
            used[j] = used.get(j, 0) + count
    return sorted(used, key=lambda j: (-used[j], j))[:SCREENED_FEATURES]


def best_stump_feature(X, y, excluded):
    """The feature outside `excluded` whose best single split leaves the fewest errors in these rows."""
    n = y.size
    order = np.argsort(X, axis=0, kind="stable")
    sorted_x = np.take_along_axis(X, order, axis=0)
    left_ones = np.cumsum(y[order], axis=0)[:-1]
    left_size = np.arange(1, n)[:, None]
    right_ones = int(y.sum()) - left_ones
    errors = np.minimum(left_ones, left_size - left_ones) + np.minimum(right_ones, n - left_size - right_ones)
    errors = np.where(sorted_x[1:] != sorted_x[:-1], errors, n).min(axis=0)
    errors[list(excluded)] = n
    return int(np.argmin(errors))


def narrow_search(grid, X, y, held_rows, features, wanted, weight):
    """Exact search on a few features, adding whatever best explains the errors it leaves.

    A shallow search can miss a feature that matters only deep inside the tree, but once
    the rest of the tree exists, that feature shows up as the best split of an impure leaf.
    """
    train_rows = ~held_rows
    held_out = 1 if held_rows.any() else None
    fold = held_rows.astype(np.int64)
    X_train, y_train = X[train_rows], y[train_rows]
    for _ in range(SCREENING_ROUNDS):
        levels = [grid.levels[j] for j in features]
        depth = 1
        while depth < wanted:
            work, memory = search_work(levels, y.size, 4, depth + 1)
            if work > SCREENED_WORK or memory > MAX_TABLE_BYTES:
                break
            depth += 1
        table = CellTable(grid, y, fold, 2, depth, only=features)
        chosen, _ = table.solve(weight, held_out=held_out)
        added = []
        for rows in table.tree(chosen, held_out).leaf_rows(X_train):
            ones = int(y_train[rows].sum())
            if rows.size > 1 and min(ones, rows.size - ones) * weight > 2.0:
                added.append(best_stump_feature(X_train[rows], y_train[rows], features + added))
        if not added or len(features) >= MAX_SCREENED_FEATURES:
            break
        features = (features + added)[:MAX_SCREENED_FEATURES]
    return table


def fit_screened(fold_features, full_features, grid, X, y, fold, n_folds, n_test, wanted, limit, candidates):
    """Search deeper on only the features a shallower search used.

    Cost grows steeply with the number of features, so a much deeper search fits. Each fold
    screens on its own training rows, otherwise the estimate would see held-out labels.
    """
    costs = {factor: [] for factor in ERROR_WEIGHT_FACTORS}
    for f in range(n_folds):
        held_rows = fold == f
        held = int(held_rows.sum())
        weight = n_test / (y.size - held)
        features = fold_features[f]
        if not features:
            return
        narrow = narrow_search(grid, X, y, held_rows, features, wanted, weight)
        for factor in ERROR_WEIGHT_FACTORS:
            nodes, errors = narrow.score(narrow.solve(weight * factor, held_out=1)[0], 1)
            costs[factor].append(nodes + errors / held * n_test)
        if time.time() > limit:
            return

    weight = n_test / y.size
    features = full_features
    if features:
        narrow = narrow_search(grid, X, y, np.zeros(y.size, dtype=bool), features, wanted, weight)
        for factor in ERROR_WEIGHT_FACTORS:
            candidates.add(costs[factor], narrow.tree(narrow.solve(weight * factor)[0]))


def search_grid(grid, X, y, fold, n_folds, n_test, wanted, limit, candidates):
    """Search ever deeper while the measured speed says the next depth fits before `limit`."""
    levels = [level for level in grid.levels if level > 0]
    if not levels:
        return

    def work(depth):
        return search_work(levels, y.size, 2 * n_folds, depth)

    depth = 1
    while depth < wanted and work(depth + 1)[0] <= INSTANT_WORK and work(depth + 1)[1] <= MAX_TABLE_BYTES:
        depth += 1
    leaf_cost = 1.0 + n_test / y.size * np.bincount(y).min()
    previous_cost = None
    table = None
    while True:
        started = time.time()
        table = None  # free the shallower table before building the next one
        table, cost, solved = fit_grid(grid, y, fold, n_folds, n_test, depth, limit, candidates)
        elapsed = time.time() - started
        if depth >= wanted or solved:
            return
        if previous_cost is not None and previous_cost - 1e-9 <= cost < leaf_cost:
            return  # a real tree was found and one more level added nothing
        previous_cost = cost
        predicted = elapsed * work(depth + 1)[0] / work(depth)[0]
        if work(depth + 1)[1] > MAX_TABLE_BYTES or time.time() + predicted > limit:
            break
        depth += 1
    # screening needs only these feature lists, so the large table is freed before the narrow searches
    fold_features = [screened_features(table, n_test / (y.size - int((fold == f).sum())), f) for f in range(n_folds)]
    full_features = screened_features(table, n_test / y.size, None)
    table = None
    fit_screened(fold_features, full_features, grid, X, y, fold, n_folds, n_test, wanted, limit + SCREENING_SECONDS, candidates)


def choose_tree(candidates):
    """Compaction changes node counts, so it can change the winner near the point where
    trees stop paying for themselves: compact the leaders, then choose."""
    seen, leaders = set(), []
    for estimate, tree in sorted(candidates.trees, key=lambda c: c[0]):
        shape = (tuple(tree.feature), tuple(tree.value))
        if shape not in seen and len(leaders) < COMPACTED_LEADERS:
            seen.add(shape)
            leaders.append((estimate, tree))

    finish = time.time() + COMPACTION_SECONDS
    final_estimate, final_tree = np.inf, candidates.best_tree
    for position, (estimate, tree) in enumerate(leaders):
        remaining = finish - time.time()
        if remaining <= 0:
            break
        if estimate - MOST_COMPACTION_SAVES * len(tree) >= final_estimate:
            continue
        smaller = compact(tree, time.time() + remaining / (len(leaders) - position))
        adjusted = estimate - (len(tree) - len(smaller))
        if adjusted < final_estimate:
            final_estimate, final_tree = adjusted, smaller
    return final_tree


def train(X, y, impurity, path):
    candidates = Candidates(path, Tree.leaf(majority_label(y) if y.size else 0))
    if y.size < 2 or y.min() == y.max():
        return

    deadline = START + TIME_BUDGET_SECONDS
    n = y.size
    n_test = TEST_TO_TRAIN_RATIO * n
    n_folds = int(min(MAX_FOLDS, max(2, np.bincount(y, minlength=2).min())))
    fold = make_folds(y, n_folds)
    fallback = []

    can_interrupt = hasattr(signal, "setitimer")
    if can_interrupt:
        signal.signal(signal.SIGALRM, raise_out_of_time)
        signal.setitimer(signal.ITIMER_REAL, max(1.0, deadline - time.time()))
    try:
        candidates.add(leaf_costs(y, fold, n_folds, n_test), candidates.best_tree)
        fit_greedy(X, y, fold, n_folds, n_test, impurity, candidates, fallback)

        # enough levels for a cell to reach the size where the bound stops all splitting
        wanted = int(np.ceil(np.log2(max(n * TEST_TO_TRAIN_RATIO / 4.0, 2.0)))) + 1
        bits = min(wanted, 20)
        for make_grid, share in ((uniform_grid, 0.6), (quantile_grid, 1.0)):
            limit = time.time() + share * (deadline - time.time())
            search_grid(make_grid(X, bits), X, y, fold, n_folds, n_test, wanted, limit, candidates)
    except OutOfTime:
        pass
    except Exception as problem:  # a tree already exists, so a surprise must not lose it
        print(f"search stopped early: {problem!r}", file=sys.stderr)
    finally:
        if can_interrupt:
            signal.setitimer(signal.ITIMER_REAL, 0)

    if fallback and len(candidates.trees) <= 1:  # out of time before any estimate of a real tree
        errors = sum(min(int(y[rows].sum()), rows.size - int(y[rows].sum())) for rows in fallback[0].leaf_rows(X))
        candidates.add([len(fallback[0]) + n_test / n * errors], fallback[0])

    try:
        tree = choose_tree(candidates)
    except Exception as problem:
        print(f"compaction stopped early: {problem!r}", file=sys.stderr)
        tree = candidates.best_tree
    write_tree(path, tree)


def main():
    parser = argparse.ArgumentParser(description="Train a compact axis-aligned decision tree.")
    parser.add_argument("-m", type=int, required=True, help="number of features")
    parser.add_argument("-i", required=True, help="training CSV")
    parser.add_argument("-impurity", type=str.lower, required=True, choices=sorted(IMPURITY), help="Gini or Entropy")
    parser.add_argument("-o", required=True, help="output tree CSV")
    args = parser.parse_args()

    data = pd.read_csv(args.i, float_precision="round_trip")
    if data.shape[1] != args.m + 1:
        sys.exit(f"{args.i}: expected {args.m} feature columns and a label, got {data.shape[1]} columns")
    labels = data.iloc[:, args.m].to_numpy(dtype=np.float64)
    if not np.isin(labels, (0.0, 1.0)).all():
        sys.exit(f"{args.i}: labels must be 0 or 1")
    X = data.iloc[:, : args.m].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    # the checker sends a missing value right at every node, and -inf left at any finite threshold
    X = np.nan_to_num(X, nan=np.inf, posinf=np.inf, neginf=np.finfo(np.float64).min)
    train(X, labels.astype(np.int64), IMPURITY[args.impurity], args.o)


if __name__ == "__main__":
    main()
