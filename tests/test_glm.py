import numpy as np
import pytest
import scipy.stats as sps
import torch

from nbs_pytorch.glm import GLMConfig, _build_blocks, _generate_permutations, compute_test_stat

torch.manual_seed(0)
np.random.seed(0)


def _cfg(X, y, contrast, test, n_perms=0, exchange=None):
    return GLMConfig(
        X=torch.as_tensor(X, dtype=torch.float64),
        y=torch.as_tensor(y, dtype=torch.float64),
        contrast=torch.as_tensor(contrast, dtype=torch.float64),
        test=test,
        n_perms=n_perms,
        exchange=None if exchange is None else torch.as_tensor(exchange),
    )


def test_ttest_observed_matches_scipy_two_sample():
    n1, n2, M = 11, 13, 7
    g1 = np.random.randn(n1, M)
    g2 = np.random.randn(n2, M) + 0.8  # shifted mean so the test isn't trivially zero
    y = np.concatenate([g1, g2], axis=0)
    X = np.zeros((n1 + n2, 2))
    X[:n1, 0] = 1
    X[n1:, 1] = 1
    contrast = [-1, 1]

    out = compute_test_stat(_cfg(X, y, contrast, "ttest"))
    observed = out[0].numpy()

    expected = sps.ttest_ind(g2, g1, equal_var=True, axis=0).statistic
    np.testing.assert_allclose(observed, expected, atol=1e-8)


def test_onesample_observed_is_the_mean():
    n, M = 9, 5
    y = np.random.randn(n, M) + 0.3
    X = np.ones((n, 1))
    out = compute_test_stat(_cfg(X, y, [1], "onesample"))
    np.testing.assert_allclose(out[0].numpy(), y.mean(axis=0), atol=1e-8)


def test_ftest_no_nuisance_matches_scipy_f_oneway():
    n_per_group, M = 10, 6
    groups = [np.random.randn(n_per_group, M) + shift for shift in (0.0, 0.5, -0.3)]
    y = np.concatenate(groups, axis=0)
    n = y.shape[0]
    X = np.zeros((n, 3))
    for i in range(3):
        X[i * n_per_group:(i + 1) * n_per_group, i] = 1
    contrast = [1, 1, 1]  # no zero entries -> no nuisance regressors

    out = compute_test_stat(_cfg(X, y, contrast, "ftest"))
    observed = out[0].numpy()
    expected = sps.f_oneway(*groups).statistic
    np.testing.assert_allclose(observed, expected, atol=1e-6)


def test_ftest_with_nuisance_matches_manual_ols():
    rng = np.random.default_rng(1)
    n, M = 40, 4
    group = (rng.random(n) > 0.5).astype(float)
    covariate = rng.standard_normal(n)
    X = np.stack([group, 1 - group, covariate], axis=1)
    contrast = [1, 1, 0]  # covariate is the nuisance regressor
    beta_true = rng.standard_normal((3, M))
    y = X @ beta_true + rng.standard_normal((n, M)) * 0.5

    out = compute_test_stat(_cfg(X, y, contrast, "ftest"))
    observed = out[0].numpy()

    # Manual full vs. reduced model F-test, independent of the batched
    # pinv-based implementation under test.
    p = X.shape[1]
    b_full, *_ = np.linalg.lstsq(X, y, rcond=None)
    fitted_full = X @ b_full
    sse = ((y - fitted_full) ** 2).sum(axis=0)

    X_red = np.stack([np.ones(n), covariate], axis=1)
    b_red, *_ = np.linalg.lstsq(X_red, y, rcond=None)
    fitted_red = X_red @ b_red
    ssr = ((fitted_full - y.mean(axis=0)) ** 2).sum(axis=0)
    ssr_red = ((fitted_red - y.mean(axis=0)) ** 2).sum(axis=0)
    v = 1  # 2 contrast columns - 1
    expected = ((ssr - ssr_red) / v) / (sse / (n - p))

    np.testing.assert_allclose(observed, expected, atol=1e-5)


def test_permutation_output_shape_and_first_row_unpermuted():
    n, M, K = 12, 3, 25
    y = np.random.randn(n, M)
    X = np.ones((n, 1))
    cfg = _cfg(X, y, [1], "onesample", n_perms=K)
    out = compute_test_stat(cfg)
    assert out.shape == (K + 1, M)
    np.testing.assert_allclose(out[0].numpy(), y.mean(axis=0), atol=1e-8)


def test_zero_variance_edge_forced_to_zero_not_nan():
    n, M = 10, 2
    y = np.zeros((n, M))
    X = np.column_stack([np.ones(n), (np.arange(n) % 2).astype(float)])
    cfg = _cfg(X, y, [0, 1], "ttest", n_perms=5)
    out = compute_test_stat(cfg)
    assert torch.isfinite(out).all()
    assert torch.all(out == 0)


def test_exchange_blocks_only_permute_within_block():
    exchange = torch.tensor([1, 2, 3, 1, 2, 3])
    blk_ind = _build_blocks(exchange)
    idx_perm = _generate_permutations(
        count=50, n=6, include_identity_first=True, blk_ind=blk_ind,
        device=torch.device("cpu"), generator=torch.Generator().manual_seed(0),
    )
    # block 0 ('1') lives at positions [0, 3]; block 1 ('2') at [1, 4]; block 2 ('3') at [2, 5]
    for positions in ([0, 3], [1, 4], [2, 5]):
        perm_values = idx_perm[:, positions]
        for row in perm_values:
            assert sorted(row.tolist()) == positions

    assert idx_perm[0].tolist() == [0, 1, 2, 3, 4, 5]


def test_mismatched_block_sizes_raise():
    exchange = torch.tensor([1, 1, 2])
    with pytest.raises(ValueError):
        _build_blocks(exchange)
