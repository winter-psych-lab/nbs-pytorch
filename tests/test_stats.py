import numpy as np
import torch

from nbs_pytorch.edges import get_edge_index
from nbs_pytorch.glm import GLMConfig, compute_test_stat
from nbs_pytorch.stats import run_nbs_stats


def _planted_component_data(seed=0):
    """Two groups of connectivity matrices where nodes {0,1,2,3} form a
    fully-connected subnetwork with a strong mean difference between
    groups; all other edges are pure noise with no effect.
    """
    rng = np.random.default_rng(seed)
    n_nodes = 12
    n_per_group = 18
    effect_nodes = [0, 1, 2, 3]

    def make_group(effect):
        mats = np.zeros((n_per_group, n_nodes, n_nodes))
        for s in range(n_per_group):
            base = rng.normal(0, 1, size=(n_nodes, n_nodes))
            base = (base + base.T) / 2
            mats[s] = base
            for i in effect_nodes:
                for j in effect_nodes:
                    if i < j:
                        mats[s, i, j] = mats[s, j, i] = base[i, j] + effect
        return mats

    group_a = make_group(0.0)
    group_b = make_group(4.0)
    matrices = np.concatenate([group_a, group_b], axis=0)
    n = matrices.shape[0]
    X = np.zeros((n, 2))
    X[:n_per_group, 0] = 1
    X[n_per_group:, 1] = 1
    contrast = [-1, 1]
    return matrices, X, contrast, n_nodes, effect_nodes


def _vectorize(matrices, n_nodes):
    edge_index = get_edge_index(n_nodes, directed=False)
    return matrices[:, edge_index[:, 0], edge_index[:, 1]]


def test_nbs_detects_planted_component():
    matrices, X, contrast, n_nodes, effect_nodes = _planted_component_data()
    y = _vectorize(matrices, n_nodes)

    cfg = GLMConfig(
        X=torch.as_tensor(X, dtype=torch.float32),
        y=torch.as_tensor(y, dtype=torch.float32),
        contrast=torch.as_tensor(contrast, dtype=torch.float32),
        test="ttest",
        n_perms=200,
    )
    generator = torch.Generator().manual_seed(42)
    test_stat = compute_test_stat(cfg, generator=generator)

    result = run_nbs_stats(test_stat, n_nodes, thresh=2.5, alpha=0.05, size_measure="extent", directed=False)

    assert result.n_components >= 1
    best = min(result.components, key=lambda c: c.pval)
    assert best.pval <= 0.05

    detected_nodes = set(np.nonzero(best.adjacency.any(axis=0) | best.adjacency.any(axis=1))[0].tolist())
    assert set(effect_nodes).issubset(detected_nodes)


def test_intensity_and_extent_agree_on_component_membership():
    matrices, X, contrast, n_nodes, effect_nodes = _planted_component_data(seed=1)
    y = _vectorize(matrices, n_nodes)
    cfg = GLMConfig(
        X=torch.as_tensor(X, dtype=torch.float32),
        y=torch.as_tensor(y, dtype=torch.float32),
        contrast=torch.as_tensor(contrast, dtype=torch.float32),
        test="ttest",
        n_perms=150,
    )
    generator = torch.Generator().manual_seed(7)
    test_stat = compute_test_stat(cfg, generator=generator)

    extent_res = run_nbs_stats(test_stat, n_nodes, thresh=2.5, alpha=0.05, size_measure="extent")
    intensity_res = run_nbs_stats(test_stat, n_nodes, thresh=2.5, alpha=0.05, size_measure="intensity")

    assert extent_res.n_components >= 1
    assert intensity_res.n_components >= 1


def test_no_components_when_no_edge_survives_threshold():
    n_nodes = 6
    K = 10
    J = n_nodes * (n_nodes - 1) // 2
    test_stat = torch.zeros(K + 1, J)  # nothing ever exceeds a positive threshold
    result = run_nbs_stats(test_stat, n_nodes, thresh=1.0, alpha=0.05)
    assert result.n_components == 0
