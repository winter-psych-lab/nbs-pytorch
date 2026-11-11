"""Simes procedure false discovery rate control over individual edges.

Reimplements NBSfdr.m: an alternative to the network-component approach that
controls FDR edge-by-edge instead of forming suprathreshold components.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

from .edges import get_edge_index


@dataclass
class FDRResult:
    adjacency: Optional[np.ndarray]  # (N, N) bool, or None if nothing survives
    pval: Optional[float]            # the alpha threshold itself, per NBSfdr.m semantics
    n_edges: int


def run_nbs_fdr(test_stat: torch.Tensor, n_nodes: int, alpha: float, directed: bool = False) -> FDRResult:
    """test_stat: (K+1, J). Row 0 observed, rows 1..K the permutation null."""
    stat_cpu = test_stat.detach().cpu()
    K = stat_cpu.shape[0] - 1
    J = stat_cpu.shape[1]
    observed = stat_cpu[0]
    perms = stat_cpu[1 : K + 1]

    # NBS v1.1.2+: "<=" not "<"
    pvals = (observed.unsqueeze(0) <= perms).to(torch.float64).mean(dim=0).numpy()

    order = np.argsort(pvals, kind="stable")
    sorted_p = pvals[order]
    ranks = np.arange(1, J + 1)
    simes_pass = sorted_p <= (ranks / J) * alpha

    hits = np.nonzero(simes_pass)[0]
    if hits.size == 0:
        return FDRResult(adjacency=None, pval=None, n_edges=0)

    cutoff = int(hits.max())
    sig_positions = order[: cutoff + 1]

    edge_index = get_edge_index(n_nodes, directed)
    mask = torch.zeros(J, dtype=torch.bool)
    mask[sig_positions] = True
    adj = torch.zeros(n_nodes, n_nodes, dtype=torch.bool)
    ii, jj = edge_index[mask, 0], edge_index[mask, 1]
    adj[ii, jj] = True
    if not directed:
        adj[jj, ii] = True

    return FDRResult(adjacency=adj.numpy(), pval=alpha, n_edges=int(mask.sum()))
