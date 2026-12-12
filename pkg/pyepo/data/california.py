"""
California Housing data for real-world knapsack problem.

From: "Solver-Free Decision-Focused Learning for Linear Optimization Problems"
(Berden et al., NeurIPS 2025)

Each predict-then-optimize instance groups `num_items` houses.
Features are the 8 standard California Housing features; costs are MedHouseVal.
"""

import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def genData(n_train=500, n_val=500, n_test=250, num_items=150, seed=0):
    """Generate California Housing knapsack instances.

    Args:
        n_train: number of training instances
        n_val: number of validation instances
        n_test: number of test instances
        num_items: houses per instance (= knapsack items)
        seed: random seed for instance construction

    Returns:
        tuple: (x_train, c_train, x_val, c_val, x_test, c_test)
            x shapes: (n_instances, num_items * 8)
            c shapes: (n_instances, num_items)
    """
    rng = np.random.RandomState(seed)

    california = fetch_california_housing()
    features = california.data.astype(np.float64)   # (20640, 8)
    targets = california.target.astype(np.float64)   # (20640,)

    # Fixed splits matching the original paper
    feat_tmp, feat_test, tgt_tmp, tgt_test = train_test_split(
        features, targets, test_size=0.25, random_state=42
    )
    feat_train, feat_val, tgt_train, tgt_val = train_test_split(
        feat_tmp, tgt_tmp, test_size=0.33, random_state=42
    )

    # Standardize features (fit on train only)
    scaler = StandardScaler()
    feat_train = scaler.fit_transform(feat_train)
    feat_val = scaler.transform(feat_val)
    feat_test = scaler.transform(feat_test)

    def create_instances(feats, tgts, n_instances, n_items):
        total = n_instances * n_items
        if total > len(feats):
            idx = rng.choice(len(feats), size=total, replace=True)
        else:
            idx = rng.permutation(len(feats))[:total]
        x = feats[idx].reshape(n_instances, n_items * feats.shape[1])
        c = tgts[idx].reshape(n_instances, n_items)
        return x, c

    x_train, c_train = create_instances(feat_train, tgt_train, n_train, num_items)
    x_val, c_val = create_instances(feat_val, tgt_val, n_val, num_items)
    x_test, c_test = create_instances(feat_test, tgt_test, n_test, num_items)

    return x_train, c_train, x_val, c_val, x_test, c_test
