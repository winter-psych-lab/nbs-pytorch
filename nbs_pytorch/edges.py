"""Canonical edge ordering shared by every module that maps between an
N x N connectivity matrix and the flat per-edge arrays used by the GLM.

Undirected networks only need the upper triangle (i < j). Directed networks
(dNBS) need every off-diagonal pair, since adjacency is not symmetric.
"""
from __future__ import annotations

import torch


def get_edge_index(n_nodes: int, directed: bool) -> torch.Tensor:
    """Return a (J, 2) long tensor of (row, col) node pairs.

    Undirected: J = N*(N-1)/2, row-major upper triangle (i < j).
    Directed:   J = N*(N-1),   row-major, all i != j.
    """
    if directed:
        idx = (~torch.eye(n_nodes, dtype=torch.bool)).nonzero(as_tuple=False)
    else:
        idx = torch.triu_indices(n_nodes, n_nodes, offset=1).T.contiguous()
    return idx


def n_edges(n_nodes: int, directed: bool) -> int:
    return n_nodes * (n_nodes - 1) if directed else n_nodes * (n_nodes - 1) // 2


def edges_to_matrix(
    values: torch.Tensor,
    edge_index: torch.Tensor,
    n_nodes: int,
    directed: bool,
    fill_value: float = 0.0,
) -> torch.Tensor:
    """Scatter a (..., J) tensor of per-edge values back into (..., N, N)."""
    *batch, _ = values.shape
    out = torch.full((*batch, n_nodes, n_nodes), fill_value, dtype=values.dtype, device=values.device)
    ii, jj = edge_index[:, 0], edge_index[:, 1]
    out[..., ii, jj] = values
    if not directed:
        out[..., jj, ii] = values
    return out
