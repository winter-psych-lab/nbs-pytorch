"""Primary thresholding, network-component extraction and permutation-based
family-wise corrected p-values.

Reimplements NBSstats.m / dNBSstats.m. The `directed` flag switches between
the undirected edge set (upper triangle, NBS) and the full off-diagonal
edge set (dNBS), matching NBSdirected.m's `ind_uplo` handling: components
are still found on the *symmetrized* adjacency (a weak connection in either
direction is enough to connect two nodes), but component size (extent /
intensity) is summed over the directed edge set without the /2 that
undirected mode needs to undo double-counting of each edge's two triangle
mirror entries.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np
import torch

from .components import connected_components
from .edges import edges_to_matrix, get_edge_index

SizeMeasure = Literal["extent", "intensity"]


@dataclass
class NBSComponent:
    adjacency: np.ndarray  # (N, N) bool, upper-triangular if undirected
    size: float
    pval: float


@dataclass
class NBSStatsResult:
    components: list[NBSComponent]
    null_dist: np.ndarray            # (K,) max component size under H0
    observed_sizes: np.ndarray       # sizes of every candidate observed component (pre alpha filter)
    test_stat_matrix: np.ndarray     # (N, N) observed test statistic

    @property
    def n_components(self) -> int:
        return len(self.components)


def _component_sizes(
    adj: torch.Tensor, labels: np.ndarray, comp_sizes: np.ndarray,
    weight_mat: Optional[torch.Tensor], directed: bool,
) -> list[tuple[int, float]]:
    """For every component with > 1 node, return (component_id, size)."""
    out = []
    labels_t = torch.as_tensor(labels)
    for comp_id in np.nonzero(comp_sizes > 1)[0]:
        node_mask = labels_t == comp_id
        sub = adj[node_mask][:, node_mask]
        if weight_mat is not None:
            w = weight_mat[node_mask][:, node_mask]
            total = float((sub.to(w.dtype) * w).sum())
        else:
            total = float(sub.sum())
        if not directed:
            total /= 2.0
        out.append((int(comp_id), total))
    return out


def _threshold_adjacency(
    row: torch.Tensor, edge_index: torch.Tensor, n_nodes: int, thresh: float, directed: bool
) -> Optional[torch.Tensor]:
    mask = row > thresh
    if not bool(mask.any()):
        return None
    adj = torch.zeros(n_nodes, n_nodes, dtype=torch.bool)
    ii, jj = edge_index[mask, 0], edge_index[mask, 1]
    adj[ii, jj] = True
    if not directed:
        adj[jj, ii] = True
    return adj


def run_nbs_stats(
    test_stat: torch.Tensor,
    n_nodes: int,
    thresh: float,
    alpha: float,
    size_measure: SizeMeasure = "extent",
    directed: bool = False,
) -> NBSStatsResult:
    """test_stat: (K+1, J) as produced by glm.compute_test_stat. Row 0 is the
    observed statistic, rows 1..K are the permutation null.
    """
    stat_cpu = test_stat.detach().cpu()
    K = stat_cpu.shape[0] - 1
    edge_index = get_edge_index(n_nodes, directed)
    intensity = size_measure.lower() == "intensity"

    def weight_matrix_for(row: torch.Tensor) -> Optional[torch.Tensor]:
        if not intensity:
            return None
        return edges_to_matrix(row - thresh, edge_index, n_nodes, directed)

    adj0 = _threshold_adjacency(stat_cpu[0], edge_index, n_nodes, thresh, directed)
    observed: list[tuple[int, float]] = []
    labels0 = comp_sizes0 = None
    if adj0 is not None:
        labels0, comp_sizes0 = connected_components(adj0)
        observed = _component_sizes(adj0, labels0, comp_sizes0, weight_matrix_for(stat_cpu[0]), directed)

    null_dist = np.zeros(K)
    for k in range(1, K + 1):
        adjk = _threshold_adjacency(stat_cpu[k], edge_index, n_nodes, thresh, directed)
        if adjk is None:
            continue
        labelsk, comp_sizesk = connected_components(adjk)
        sizes_k = _component_sizes(adjk, labelsk, comp_sizesk, weight_matrix_for(stat_cpu[k]), directed)
        if sizes_k:
            null_dist[k - 1] = max(sz for _, sz in sizes_k)

    components: list[NBSComponent] = []
    for comp_id, size in observed:
        pval = float((null_dist >= size).sum()) / K if K > 0 else 1.0
        if pval <= alpha:
            node_mask = torch.as_tensor(labels0) == comp_id
            sub_adj = adj0.clone()
            sub_adj[~node_mask] = False
            sub_adj[:, ~node_mask] = False
            if not directed:
                sub_adj = torch.triu(sub_adj, diagonal=1)
            components.append(NBSComponent(adjacency=sub_adj.numpy(), size=size, pval=pval))

    test_stat_matrix = edges_to_matrix(stat_cpu[0], edge_index, n_nodes, directed)
    return NBSStatsResult(
        components=components,
        null_dist=null_dist,
        observed_sizes=np.array([s for _, s in observed], dtype=float),
        test_stat_matrix=test_stat_matrix.numpy(),
    )
