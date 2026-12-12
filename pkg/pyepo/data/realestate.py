"""
Real-estate building data for real-world knapsack problem.

From: "Predict, then Optimize with Interior Point Method" (NeurIPS 2020, Mandi et al.)

Each predict-then-optimize instance groups `num_items` properties.
Features are property attributes (7) + flattened economic lags (5x19=95) = 102 per property.
Costs are the standardized actual sales prices.
"""

import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


_DATA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))),
    "experiments", "real_estate_knapsack", "data",
)


def _load_and_flatten(data_dir=None):
    """Load property data and extract per-property feature vectors.

    Returns:
        features: (372, 7) float64 — 7 property features
        targets:  (372,) float64 — actual sales prices (already scaled)
        costs:    (372,) float64 — actual construction costs (raw)
    """
    data_dir = data_dir or _DATA_DIR
    prop = pd.read_pickle(os.path.join(data_dir, "scaled_property_features.pkl"))

    prop_sorted = prop.sort_values("Sl")

    # Property features: cols 6-12 (7 features)
    features = prop_sorted.iloc[:, 6:13].values.astype(np.float64)
    targets = prop_sorted.iloc[:, 13].values.astype(np.float64)  # already standardized
    costs = prop_sorted.iloc[:, 14].values.astype(np.float64)    # construction costs

    return features, targets, costs


def genData(n_train=500, n_val=500, n_test=250, num_items=50, seed=0, data_dir=None):
    """Generate real-estate knapsack instances.

    Each instance groups `num_items` properties drawn (with replacement)
    from the underlying 372 building records.

    Args:
        n_train: number of training instances
        n_val: number of validation instances
        n_test: number of test instances
        num_items: properties per instance (= knapsack items)
        seed: random seed for instance construction
        data_dir: override data directory

    Returns:
        tuple: (x_train, c_train, x_val, c_val, x_test, c_test, weights, caps)
            x shapes: (n_instances, num_items * 7)
            c shapes: (n_instances, num_items)
            weights: (5, num_items) — derived from real construction costs
            caps: (5,) — 0.5 * sum of each weight row
    """
    rng = np.random.RandomState(seed)

    features, targets, costs = _load_and_flatten(data_dir)

    # Split properties into train/val/test pools (60/20/20)
    idx_tmp, idx_test = train_test_split(
        np.arange(len(features)), test_size=0.20, random_state=42
    )
    idx_train, idx_val = train_test_split(
        idx_tmp, test_size=0.25, random_state=42
    )

    feat_train, tgt_train = features[idx_train], targets[idx_train]
    feat_val, tgt_val = features[idx_val], targets[idx_val]
    feat_test, tgt_test = features[idx_test], targets[idx_test]

    # Standardize features (fit on train pool only)
    scaler = StandardScaler()
    feat_train = scaler.fit_transform(feat_train)
    feat_val = scaler.transform(feat_val)
    feat_test = scaler.transform(feat_test)

    def create_instances(feats, tgts, n_instances, n_items):
        total = n_instances * n_items
        idx = rng.choice(len(feats), size=total, replace=True)
        x = feats[idx].reshape(n_instances, n_items * feats.shape[1])
        c = tgts[idx].reshape(n_instances, n_items)
        return x, c

    x_train, c_train = create_instances(feat_train, tgt_train, n_train, num_items)
    x_val, c_val = create_instances(feat_val, tgt_val, n_val, num_items)
    x_test, c_test = create_instances(feat_test, tgt_test, n_test, num_items)

    # Knapsack weights from real construction costs (5 constraints, like synthetic KS)
    # Normalize to [1, 10] range to match synthetic KS scale
    raw_weights = rng.choice(costs, size=(5, num_items))
    c_min, c_max = costs.min(), costs.max()
    weights = 1.0 + 9.0 * (raw_weights - c_min) / (c_max - c_min)  # [1, 10]
    caps = 0.5 * weights.sum(axis=1)

    return x_train, c_train, x_val, c_val, x_test, c_test, weights, caps
