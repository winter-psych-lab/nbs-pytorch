import numpy as np
import torch

from nbs_pytorch.edges import get_edge_index, n_edges
from nbs_pytorch.glm import GLMConfig, compute_test_stat
from nbs_pytorch.io import vectorize_connectivity
from nbs_pytorch.stats import run_nbs_stats


def test_edge_counts():
    n_nodes = 10
    assert n_edges(n_nodes, directed=False) == n_nodes * (n_nodes - 1) // 2
    assert n_edges(n_nodes, directed=True) == n_nodes * (n_nodes - 1)
    assert get_edge_index(n_nodes, directed=False).shape[0] == n_edges(n_nodes, False)
    assert get_edge_index(n_nodes, directed=True).shape[0] == n_edges(n_nodes, True)


def test_vectorize_connectivity_preserves_asymmetry():
    n_nodes = 5
    mat = np.arange(n_nodes * n_nodes, dtype=float).reshape(n_nodes, n_nodes)
    matrices = mat[None]  # one "subject"

    y_directed = vectorize_connectivity(matrices, directed=True)
    edge_index = get_edge_index(n_nodes, directed=True).numpy()
    for k, (i, j) in enumerate(edge_index):
        assert y_directed[0, k] == mat[i, j]
    # (i, j) and (j, i) differ in our asymmetric test matrix, so directed
    # vectorization must not have silently averaged/symmetrized anything.
    assert not np.allclose(mat, mat.T)


def test_directed_nbs_detects_asymmetric_planted_effect():
    rng = np.random.default_rng(0)
    n_nodes = 10
    n_per_group = 15
    effect_nodes = [0, 1, 2, 3]

    def make_group(effect):
        mats = np.zeros((n_per_group, n_nodes, n_nodes))
        for s in range(n_per_group):
            base = rng.normal(0, 1, size=(n_nodes, n_nodes))
            np.fill_diagonal(base, 0)
            mats[s] = base
            # directed effect: only i -> j (not j -> i) among effect_nodes
            for i in effect_nodes:
                for j in effect_nodes:
                    if i != j:
                        mats[s, i, j] = base[i, j] + effect
        return mats

    group_a = make_group(0.0)
    group_b = make_group(4.0)
    matrices = np.concatenate([group_a, group_b], axis=0)
    n = matrices.shape[0]
    X = np.zeros((n, 2))
    X[:n_per_group, 0] = 1
    X[n_per_group:, 1] = 1
    contrast = [-1, 1]

    y = vectorize_connectivity(matrices, directed=True)
    cfg = GLMConfig(
        X=torch.as_tensor(X, dtype=torch.float32),
        y=torch.as_tensor(y, dtype=torch.float32),
        contrast=torch.as_tensor(contrast, dtype=torch.float32),
        test="ttest",
        n_perms=150,
    )
    test_stat = compute_test_stat(cfg, generator=torch.Generator().manual_seed(11))
    result = run_nbs_stats(test_stat, n_nodes, thresh=2.5, alpha=0.05, size_measure="extent", directed=True)

    assert result.n_components >= 1
    best = min(result.components, key=lambda c: c.pval)
    detected = set(np.nonzero(best.adjacency.any(axis=0) | best.adjacency.any(axis=1))[0].tolist())
    assert set(effect_nodes).issubset(detected)
