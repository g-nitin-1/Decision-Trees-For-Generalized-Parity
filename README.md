# Decision Trees for Generalized Parity

This project studies binary decision trees on synthetic checkerboard-style data. In a parity problem, the class depends on interactions between features, so a useful split may have little immediate impurity gain. The project compares greedy growth, validation-based pruning, and a search that scores complete subtrees.

## Code and methods

| Script | What it does |
| --- | --- |
| [`gen_tree.py`](gen_tree.py) | Grows an axis-aligned tree using Gini impurity or entropy and exports it in preorder. |
| [`prune_tree.py`](prune_tree.py) | Visits nodes from the bottom up and replaces a subtree with a leaf when validation errors do not increase. |
| [`advanced_tree.py`](advanced_tree.py) | Uses dynamic programming over candidate grid cuts to trade off training errors and node count. It selects candidates with cross-validation and compacts top trees while preserving their predictions. |

## Run the project

Install the dependencies with `python -m pip install numpy pandas`. Provide CSVs with a header, `m` numeric feature columns, and one final label column containing `0` or `1`. Use the same feature order in both splits. The example uses three features.

~~~bash
python gen_tree.py -m 3 -i data/train.csv -impurity Gini -o outputs/tree.csv
python prune_tree.py -m 3 -t outputs/tree.csv -v data/val.csv -o outputs/pruned_tree.csv
python advanced_tree.py -m 3 -i data/train.csv -impurity Entropy -o outputs/compact_tree.csv
~~~

The first command produces a tree for the second command to prune. The advanced search creates its own validation folds from the training file. Each output CSV records node IDs, split features and thresholds, child IDs, and subtree sizes. A split sends values at or below the threshold left. At a leaf, the threshold field holds the predicted label.

## Results

The reported score is **(test errors + number of nodes) / number of test rows**, with lower values better. On the depth-6 synthetic benchmark, the mean score was **0.102** for the compact search, **0.429** for the pruned baseline, and **0.823** for the greedy baseline. The [project report](report.pdf) shows how the score changes with depth, dimensionality, and noise.
