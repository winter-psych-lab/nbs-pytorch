"""Connected components of a thresholded, undirected adjacency matrix.

Equivalent to get_components.m (and get_components_dNBS.m, which is
byte-for-byte the same function) from the original NBS distribution: both
compute connected components of an undirected graph. The original uses a
Dulmage-Mendelsohn decomposition as an implementation trick; scipy's
connected_components gives the identical partition of nodes using a
standard BFS-based algorithm, which is all NBSstats actually relies on.

This step stays on the CPU by design (per user decision): it is cheap
relative to the GLM/permutation step, and connected-components algorithms
are not a good fit for GPU execution at the node counts NBS is normally
used with (tens to a few thousand nodes).
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components as _scipy_connected_components


def connected_components(adjacency: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """adjacency: (N, N) bool/float tensor (need not be symmetric; it is
    symmetrized internally, matching `adj = adj | adj'` in get_components.m).

    Returns:
        labels:      (N,) int array, component id per node (0-indexed)
        comp_sizes:  (n_components,) int array, number of nodes per component
    """
    adj_np = adjacency.detach().cpu().numpy()
    adj_sym = np.logical_or(adj_np, adj_np.T)
    n_comp, labels = _scipy_connected_components(csr_matrix(adj_sym), directed=False)
    comp_sizes = np.bincount(labels, minlength=n_comp)
    return labels, comp_sizes
