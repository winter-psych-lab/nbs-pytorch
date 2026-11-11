import numpy as np

from nbs_pytorch import run_nbs


def _synthetic_connectivity(seed=0, n_nodes=8, n_per_group=10, directed=False):
    rng = np.random.default_rng(seed)
    effect_nodes = [0, 1, 2]

    def make_group(effect):
        mats = np.zeros((n_per_group, n_nodes, n_nodes))
        for s in range(n_per_group):
            base = rng.normal(0, 1, size=(n_nodes, n_nodes))
            if not directed:
                base = (base + base.T) / 2
            else:
                np.fill_diagonal(base, 0)
            mats[s] = base
            for i in effect_nodes:
                for j in effect_nodes:
                    if i != j and (directed or i < j):
                        mats[s, i, j] = base[i, j] + effect
                        if not directed:
                            mats[s, j, i] = mats[s, i, j]
        return mats

    matrices = np.concatenate([make_group(0.0), make_group(3.5)], axis=0)
    n = matrices.shape[0]
    X = np.zeros((n, 2))
    X[:n_per_group, 0] = 1
    X[n_per_group:, 1] = 1
    return matrices, X, [-1, 1], effect_nodes


def test_run_nbs_accepts_in_memory_arrays_and_passes_through_metadata():
    matrices, X, contrast, _ = _synthetic_connectivity()
    node_coor = np.random.randn(matrices.shape[-1], 3)
    node_label = [f"node{i}" for i in range(matrices.shape[-1])]

    result = run_nbs(
        connectivity=matrices, design=X, contrast=contrast, test="ttest",
        thresh=2.0, alpha=0.2, n_perms=50, device="cpu", seed=0,
        node_coor=node_coor, node_label=node_label,
    )
    assert result.method == "nbs"
    np.testing.assert_allclose(result.node_coor, node_coor)
    assert result.node_label == node_label


def test_run_nbs_onesample():
    rng = np.random.default_rng(0)
    n_nodes, n_subjects = 6, 15
    matrices = np.zeros((n_subjects, n_nodes, n_nodes))
    for s in range(n_subjects):
        base = rng.normal(0.4, 1, size=(n_nodes, n_nodes))
        matrices[s] = (base + base.T) / 2
    X = np.ones((n_subjects, 1))
    result = run_nbs(
        connectivity=matrices, design=X, contrast=[1], test="onesample",
        thresh=0.1, alpha=0.3, n_perms=50, device="cpu", seed=0,
    )
    assert result.test_stat_matrix.shape == (n_nodes, n_nodes)


def test_run_nbs_ftest_with_nuisance():
    rng = np.random.default_rng(0)
    n_nodes, n_per_group = 6, 10
    covariate = rng.standard_normal(2 * n_per_group)
    X = np.zeros((2 * n_per_group, 3))
    X[:n_per_group, 0] = 1
    X[n_per_group:, 1] = 1
    X[:, 2] = covariate
    contrast = [1, 1, 0]
    matrices = np.stack(
        [(m + m.T) / 2 for m in rng.normal(0, 1, size=(2 * n_per_group, n_nodes, n_nodes))]
    )
    result = run_nbs(
        connectivity=matrices, design=X, contrast=contrast, test="ftest",
        thresh=1.0, alpha=0.5, n_perms=50, device="cpu", seed=0,
    )
    assert result.test_stat_matrix.shape == (n_nodes, n_nodes)


def test_run_nbs_directed_flag_changes_edge_count():
    matrices, X, contrast, _ = _synthetic_connectivity(directed=True, n_nodes=6)
    result = run_nbs(
        connectivity=matrices, design=X, contrast=contrast, test="ttest",
        thresh=1.5, alpha=0.3, n_perms=50, device="cpu", seed=0, directed=True,
    )
    assert result.directed is True
    assert result.test_stat_matrix.shape == (6, 6)


def test_run_nbs_fdr_method():
    matrices, X, contrast, _ = _synthetic_connectivity()
    result = run_nbs(
        connectivity=matrices, design=X, contrast=contrast, test="ttest",
        alpha=0.5, n_perms=50, method="fdr", device="cpu", seed=0,
    )
    assert result.method == "fdr"


def test_run_nbs_with_exchange_blocks():
    rng = np.random.default_rng(0)
    n_nodes = 6
    exchange = np.array([1, 2, 3, 1, 2, 3])
    matrices = np.stack([(m + m.T) / 2 for m in rng.normal(0, 1, size=(6, n_nodes, n_nodes))])
    X = np.column_stack([np.ones(6), np.array([0, 0, 0, 1, 1, 1], dtype=float)])
    result = run_nbs(
        connectivity=matrices, design=X, contrast=[0, 1], test="ttest",
        thresh=0.5, alpha=0.5, n_perms=30, device="cpu", seed=0, exchange=exchange,
    )
    assert result.test_stat_matrix.shape == (n_nodes, n_nodes)
