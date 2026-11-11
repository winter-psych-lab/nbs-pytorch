from pathlib import Path

import numpy as np
import pytest
import torch

from nbs_pytorch import run_nbs

EXAMPLE_DIR = (
    Path(__file__).resolve().parents[1]
    / "nbs-current" / "NITRC-multi-file-downloads" / "NBS1.2" / "SchizophreniaExample"
)


def _run(device):
    return run_nbs(
        connectivity=EXAMPLE_DIR / "matrices",
        design=EXAMPLE_DIR / "designMatrix.txt",
        contrast=[-1, 1],
        test="ttest",
        thresh=3.1,
        alpha=0.05,
        n_perms=50,
        device=device,
        seed=123,
        node_coor=EXAMPLE_DIR / "COG.txt",
        node_label=EXAMPLE_DIR / "nodeLabels.txt",
    )


def test_schizophrenia_example_runs_end_to_end_on_cpu():
    result = run_nbs(
        connectivity=EXAMPLE_DIR / "matrices",
        design=EXAMPLE_DIR / "designMatrix.txt",
        contrast=[-1, 1],
        test="ttest",
        thresh=3.1,
        alpha=0.05,
        n_perms=50,
        device="cpu",
        seed=0,
    )
    assert result.n_nodes == 74
    assert result.test_stat_matrix.shape == (74, 74)
    # Known-asymmetric diagnostic: the observed statistic matrix must be
    # symmetric for an undirected run.
    np.testing.assert_allclose(result.test_stat_matrix, result.test_stat_matrix.T, atol=1e-5)


def test_schizophrenia_example_fdr_runs_end_to_end():
    result = run_nbs(
        connectivity=EXAMPLE_DIR / "matrices",
        design=EXAMPLE_DIR / "designMatrix.txt",
        contrast=[-1, 1],
        test="ttest",
        alpha=0.05,
        n_perms=50,
        method="fdr",
        device="cpu",
        seed=0,
    )
    assert result.method == "fdr"
    assert result.test_stat_matrix.shape == (74, 74)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
def test_cpu_and_cuda_agree_on_observed_statistic():
    """The permutation draws differ between CPU and CUDA RNGs even with the
    same seed, but the *observed* statistic (row 0, no permutation) is a
    deterministic function of the data only - it must match exactly.
    """
    cpu_result = _run("cpu")
    cuda_result = _run("cuda")

    np.testing.assert_allclose(
        cpu_result.test_stat_matrix, cuda_result.test_stat_matrix, atol=1e-3, rtol=1e-3
    )
