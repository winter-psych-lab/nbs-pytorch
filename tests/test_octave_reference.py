"""Cross-validation against the ORIGINAL MATLAB-compatible NBS v1.2 code
(NBSglm.m / NBSstats.m), run headlessly under GNU Octave on the bundled
SchizophreniaExample dataset. See scripts/generate_octave_reference.m for
how these fixtures were produced.

The permutation null differs between Octave and this PyTorch
reimplementation (different RNG streams entirely), so p-values are not
expected to match bit-for-bit. What's checked here instead:

  1. The *observed* test statistic (row 0, no permutation) is a purely
     deterministic function of the data - no RNG involved - and must match
     the original to floating-point precision.
  2. The candidate suprathreshold component is likewise determined entirely
     by the observed statistic and the fixed primary threshold, not by the
     permutation null, so its edge set must be exactly identical.
  3. The corrected p-value should still land in the same ballpark and lead
     to the same significance conclusion.
"""
from pathlib import Path

import numpy as np
import torch

from nbs_pytorch import io as nbs_io
from nbs_pytorch import run_nbs
from nbs_pytorch.edges import edges_to_matrix, get_edge_index
from nbs_pytorch.glm import GLMConfig, compute_test_stat

EXAMPLE_DIR = (
    Path(__file__).resolve().parents[1]
    / "nbs-current" / "NITRC-multi-file-downloads" / "NBS1.2" / "SchizophreniaExample"
)
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "octave_reference"


def test_observed_test_statistic_matches_original_nbsglm():
    conn = nbs_io.read_connectivity_matrices(EXAMPLE_DIR / "matrices")
    X = nbs_io.read_design_matrix(EXAMPLE_DIR / "designMatrix.txt")
    y = nbs_io.vectorize_connectivity(conn, directed=False)
    n_nodes = conn.shape[-1]

    cfg = GLMConfig(
        X=torch.as_tensor(X, dtype=torch.float64),
        y=torch.as_tensor(y, dtype=torch.float64),
        contrast=torch.as_tensor([-1, 1], dtype=torch.float64),
        test="ttest",
        n_perms=0,
    )
    out = compute_test_stat(cfg)
    edge_index = get_edge_index(n_nodes, directed=False)
    py_mat = edges_to_matrix(out[0], edge_index, n_nodes, directed=False).numpy()

    octave_mat = np.loadtxt(FIXTURES / "octave_observed_test_stat.txt")
    np.testing.assert_allclose(py_mat, octave_mat, atol=1e-8)


def test_detected_component_matches_original_nbsstats():
    result = run_nbs(
        connectivity=EXAMPLE_DIR / "matrices",
        design=EXAMPLE_DIR / "designMatrix.txt",
        contrast=[-1, 1],
        test="ttest",
        thresh=3.1,
        alpha=0.05,
        n_perms=5000,
        device="cpu",
        seed=1,
    )
    assert result.n_components == 1

    octave_adj = np.loadtxt(FIXTURES / "octave_component_1.txt").astype(bool)
    assert octave_adj.sum() == 40  # as produced by the original NBSstats.m

    py_adj = result.components[0].adjacency
    assert py_adj.sum() == 40
    np.testing.assert_array_equal(py_adj, octave_adj)

    # Independent RNG streams -> not bit-identical, but should agree closely
    # and both clear the same alpha=0.05 threshold.
    octave_pval = 0.0350
    assert abs(result.pvals[0] - octave_pval) < 0.03
    assert result.pvals[0] <= 0.05
