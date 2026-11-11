"""High-level entry point tying I/O, the GLM permutation engine and
component/FDR inference together. Equivalent to NBSrun.m / dNBSrun.m, minus
the GUI plumbing (there is no UI.*.ok bookkeeping here; invalid input simply
raises).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional, Sequence, Union

import numpy as np
import torch

from . import io as _io
from .edges import n_edges
from .fdr import run_nbs_fdr
from .glm import GLMConfig, compute_test_stat
from .stats import NBSStatsResult, run_nbs_stats

TestType = Literal["onesample", "ttest", "ftest"]
SizeMeasure = Literal["extent", "intensity"]
Method = Literal["nbs", "fdr"]
ArrayLike = Union[np.ndarray, torch.Tensor, str, Path]


@dataclass
class NBSResult:
    method: Method
    n_nodes: int
    directed: bool
    test_stat_matrix: np.ndarray
    components: list = field(default_factory=list)   # list[NBSComponent] (method="nbs")
    pvals: list = field(default_factory=list)
    null_dist: Optional[np.ndarray] = None
    fdr_adjacency: Optional[np.ndarray] = None        # method="fdr"
    node_coor: Optional[np.ndarray] = None
    node_label: Optional[list] = None

    @property
    def n_components(self) -> int:
        return len(self.components)


def _as_array(x: ArrayLike, reader) -> np.ndarray:
    if isinstance(x, (str, Path)):
        return reader(x)
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _resolve_device(device: Optional[Union[str, torch.device]]) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_nbs(
    connectivity: ArrayLike,
    design: ArrayLike,
    contrast: ArrayLike,
    test: TestType = "ttest",
    thresh: float = 3.1,
    alpha: float = 0.05,
    n_perms: int = 5000,
    size_measure: SizeMeasure = "extent",
    method: Method = "nbs",
    exchange: Optional[ArrayLike] = None,
    directed: bool = False,
    node_coor: Optional[ArrayLike] = None,
    node_label: Optional[Sequence[str]] = None,
    device: Optional[Union[str, torch.device]] = None,
    dtype: torch.dtype = torch.float32,
    perm_batch_size: Optional[int] = None,
    seed: Optional[int] = None,
) -> NBSResult:
    """Run the Network-Based Statistic (or its FDR alternative) on a set of
    connectivity matrices.

    Args:
        connectivity: (n_subjects, N, N) array, or a path NBSrun.m would
            accept (a directory of per-subject text files, or a .mat file).
        design: (n_subjects, p) design matrix, or a path to one.
        contrast: (p,) contrast vector (exactly one contrast, as in NBSglm).
        test: 'onesample' | 'ttest' | 'ftest'.
        thresh: primary test-statistic threshold (ignored if method='fdr').
        alpha: significance threshold (family-wise for 'nbs', FDR for 'fdr').
        n_perms: number of permutations.
        size_measure: 'extent' | 'intensity' (ignored if method='fdr').
        method: 'nbs' (network components) | 'fdr' (Simes procedure).
        exchange: optional (n_subjects,) exchange-block ids for
            repeated-measures designs.
        directed: False for symmetric connectivity (NBS), True for directed/
            asymmetric connectivity (dNBS) - uses all off-diagonal edges
            instead of only the upper triangle.
        node_coor, node_label: optional metadata carried through to the
            result, unused in the computation itself.
        device: torch device to run the GLM on; defaults to CUDA if available.
        perm_batch_size: permutations processed per GPU batch; None processes
            all permutations in a single batch (fastest, most memory).
        seed: optional RNG seed for reproducible permutations.
    """
    conn = _as_array(connectivity, _io.read_connectivity_matrices)
    X = _as_array(design, _io.read_design_matrix)
    c = _as_array(contrast, _io.read_contrast)
    n_nodes = conn.shape[-1]

    y = _io.vectorize_connectivity(conn, directed=directed)
    assert y.shape[1] == n_edges(n_nodes, directed)

    dev = _resolve_device(device)
    generator = None
    if seed is not None:
        generator = torch.Generator(device=dev)
        generator.manual_seed(seed)

    exchange_t = None
    if exchange is not None:
        exchange_arr = _as_array(exchange, _io.read_exchange)
        exchange_t = torch.as_tensor(exchange_arr, device=dev)

    cfg = GLMConfig(
        X=torch.as_tensor(X, dtype=dtype, device=dev),
        y=torch.as_tensor(y, dtype=dtype, device=dev),
        contrast=torch.as_tensor(c, dtype=dtype, device=dev),
        test=test,
        n_perms=n_perms,
        exchange=exchange_t,
    )
    test_stat = compute_test_stat(cfg, batch_size=perm_batch_size, generator=generator)

    node_coor_arr = _as_array(node_coor, _io.read_node_coor) if node_coor is not None else None
    node_label_list = (
        _io.read_node_labels(node_label) if isinstance(node_label, (str, Path)) else
        (list(node_label) if node_label is not None else None)
    )

    if method == "nbs":
        res: NBSStatsResult = run_nbs_stats(
            test_stat, n_nodes, thresh=thresh, alpha=alpha, size_measure=size_measure, directed=directed,
        )
        return NBSResult(
            method="nbs",
            n_nodes=n_nodes,
            directed=directed,
            test_stat_matrix=res.test_stat_matrix,
            components=res.components,
            pvals=[c.pval for c in res.components],
            null_dist=res.null_dist,
            node_coor=node_coor_arr,
            node_label=node_label_list,
        )
    elif method == "fdr":
        fdr_res = run_nbs_fdr(test_stat, n_nodes, alpha=alpha, directed=directed)
        from .edges import edges_to_matrix, get_edge_index

        edge_index = get_edge_index(n_nodes, directed)
        test_stat_matrix = edges_to_matrix(test_stat[0].detach().cpu(), edge_index, n_nodes, directed).numpy()
        return NBSResult(
            method="fdr",
            n_nodes=n_nodes,
            directed=directed,
            test_stat_matrix=test_stat_matrix,
            fdr_adjacency=fdr_res.adjacency,
            pvals=[fdr_res.pval] if fdr_res.pval is not None else [],
            node_coor=node_coor_arr,
            node_label=node_label_list,
        )
    else:
        raise ValueError(f"Unknown method: {method!r}, expected 'nbs' or 'fdr'")
