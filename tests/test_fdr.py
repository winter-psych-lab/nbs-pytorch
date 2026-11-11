import numpy as np
import torch

from nbs_pytorch.fdr import run_nbs_fdr
from nbs_pytorch.glm import GLMConfig, compute_test_stat
from tests.test_stats import _planted_component_data, _vectorize


def test_fdr_flags_effect_edges():
    matrices, X, contrast, n_nodes, effect_nodes = _planted_component_data(seed=2)
    y = _vectorize(matrices, n_nodes)
    cfg = GLMConfig(
        X=torch.as_tensor(X, dtype=torch.float32),
        y=torch.as_tensor(y, dtype=torch.float32),
        contrast=torch.as_tensor(contrast, dtype=torch.float32),
        test="ttest",
        n_perms=200,
    )
    test_stat = compute_test_stat(cfg, generator=torch.Generator().manual_seed(3))

    result = run_nbs_fdr(test_stat, n_nodes, alpha=0.05)
    assert result.n_edges > 0
    flagged = set(np.nonzero(result.adjacency.any(axis=0) | result.adjacency.any(axis=1))[0].tolist())
    assert set(effect_nodes).issubset(flagged)


def test_fdr_returns_none_when_nothing_survives():
    n_nodes = 6
    J = n_nodes * (n_nodes - 1) // 2
    K = 50
    rng = np.random.default_rng(0)
    # pure noise: observed row should look like any other permutation row
    test_stat = torch.as_tensor(rng.standard_normal((K + 1, J)), dtype=torch.float32)
    result = run_nbs_fdr(test_stat, n_nodes, alpha=1e-6)
    assert result.n_edges == 0
    assert result.adjacency is None
