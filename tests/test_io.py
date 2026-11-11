from pathlib import Path

import numpy as np

from nbs_pytorch import io as nbs_io

EXAMPLE_DIR = (
    Path(__file__).resolve().parents[1]
    / "nbs-current" / "NITRC-multi-file-downloads" / "NBS1.2" / "SchizophreniaExample"
)


def test_read_schizophrenia_example_matrices():
    matrices = nbs_io.read_connectivity_matrices(EXAMPLE_DIR / "matrices")
    assert matrices.ndim == 3
    n_subjects, n_nodes, n_nodes2 = matrices.shape
    assert n_nodes == n_nodes2
    assert n_subjects == 27
    # connectivity matrices in this example are symmetric with unit diagonal
    np.testing.assert_allclose(matrices[0], matrices[0].T, atol=1e-6)
    np.testing.assert_allclose(np.diagonal(matrices[0]), 1.0, atol=1e-6)


def test_read_schizophrenia_example_design_and_contrast():
    X = nbs_io.read_design_matrix(EXAMPLE_DIR / "designMatrix.txt")
    assert X.shape == (27, 2)

    c = nbs_io.read_contrast([-1, 1])
    np.testing.assert_array_equal(c, [-1, 1])


def test_read_schizophrenia_example_node_metadata():
    coor = nbs_io.read_node_coor(EXAMPLE_DIR / "COG.txt")
    labels = nbs_io.read_node_labels(EXAMPLE_DIR / "nodeLabels.txt")
    matrices = nbs_io.read_connectivity_matrices(EXAMPLE_DIR / "matrices")
    n_nodes = matrices.shape[-1]
    assert coor.shape == (n_nodes, 3)
    assert len(labels) == n_nodes
