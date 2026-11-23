"""Static network plots, covering the visualization role of NBSview.m.

NBSview.m renders an interactive MATLAB GUI: an SPM maximum-intensity-
projection brain image in three anatomical views (axial/sagittal/coronal),
with nodes placed at their MNI coordinates and significant edges drawn as
lines, plus click-to-inspect callbacks for node labels and edge test
statistics. That GUI and its background-image/icon assets (MIP.mat,
glicons.mat) are MATLAB-specific and not reproduced here.

What this module does instead: render the same underlying information
(node positions, which edges are significant, their test statistic, the
component's p-value) as a static plot - a 3D scatter/line view by default,
or the matplotlib equivalent of NBSview's three 2D anatomical projections.
Not pixel-identical or interactive, but shows the same network.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Sequence

import numpy as np

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from .api import NBSResult


def _resolve_component(result: "NBSResult", component_index: int):
    if result.method != "nbs":
        raise ValueError("plot_component requires method='nbs' results (use plot_fdr_network for method='fdr')")
    if not result.components:
        raise ValueError("No significant components in this result")
    return result.components[component_index]


def plot_component(
    result: "NBSResult",
    component_index: int = 0,
    ax: Optional["object"] = None,
    show_labels: bool = True,
    node_color: str = "black",
    edge_color: str = "blue",
    line_width: float = 2.0,
    node_size: float = 40.0,
) -> "Figure":
    """3D rendering of one significant network component, analogous to what
    NBSview.m displays when a network is selected from its listbox.

    Only nodes touched by at least one significant edge are drawn (matching
    NBSview.m's draw_nodes, which hides nodes with no incident edge).
    """
    if result.node_coor is None:
        raise ValueError("result.node_coor is required to plot a network (pass node_coor= to run_nbs)")

    comp = _resolve_component(result, component_index)
    return _plot_adjacency(
        adjacency=comp.adjacency,
        node_coor=result.node_coor,
        node_label=result.node_label,
        test_stat=result.test_stat_matrix,
        pval=comp.pval,
        title_prefix=f"Component {component_index + 1} of {result.n_components}",
        ax=ax,
        show_labels=show_labels,
        node_color=node_color,
        edge_color=edge_color,
        line_width=line_width,
        node_size=node_size,
    )


def plot_fdr_network(
    result: "NBSResult",
    ax: Optional["object"] = None,
    show_labels: bool = True,
    node_color: str = "black",
    edge_color: str = "darkorange",
    line_width: float = 2.0,
    node_size: float = 40.0,
) -> "Figure":
    """3D rendering of the edge set surviving FDR correction (method='fdr')."""
    if result.method != "fdr":
        raise ValueError("plot_fdr_network requires method='fdr' results (use plot_component for method='nbs')")
    if result.node_coor is None:
        raise ValueError("result.node_coor is required to plot a network (pass node_coor= to run_nbs)")
    if result.fdr_adjacency is None:
        raise ValueError("No edges survived FDR correction in this result")

    pval = result.pvals[0] if result.pvals else None
    return _plot_adjacency(
        adjacency=result.fdr_adjacency,
        node_coor=result.node_coor,
        node_label=result.node_label,
        test_stat=result.test_stat_matrix,
        pval=pval,
        title_prefix="FDR-significant edges",
        ax=ax,
        show_labels=show_labels,
        node_color=node_color,
        edge_color=edge_color,
        line_width=line_width,
        node_size=node_size,
    )


def _plot_adjacency(
    adjacency: np.ndarray,
    node_coor: np.ndarray,
    node_label: Optional[Sequence[str]],
    test_stat: Optional[np.ndarray],
    pval: Optional[float],
    title_prefix: str,
    ax,
    show_labels: bool,
    node_color: str,
    edge_color: str,
    line_width: float,
    node_size: float,
) -> "Figure":
    import matplotlib.pyplot as plt

    adj = np.asarray(adjacency)
    adj = adj | adj.T  # con_mat is upper-triangular; draw each edge once regardless
    ind_i, ind_j = np.nonzero(np.triu(adj, 1))

    if ax is None:
        fig = plt.figure(figsize=(7, 7))
        ax = fig.add_subplot(111, projection="3d")
    else:
        fig = ax.figure

    touched = sorted(set(ind_i.tolist()) | set(ind_j.tolist()))

    for i, j in zip(ind_i, ind_j):
        ax.plot(
            [node_coor[i, 0], node_coor[j, 0]],
            [node_coor[i, 1], node_coor[j, 1]],
            [node_coor[i, 2], node_coor[j, 2]],
            color=edge_color, linewidth=line_width, zorder=1,
        )

    if touched:
        pts = node_coor[touched]
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], color=node_color, s=node_size, zorder=2)

    if show_labels and node_label is not None:
        for i in touched:
            ax.text(node_coor[i, 0], node_coor[i, 1], node_coor[i, 2], f" {node_label[i]}", fontsize=8)

    ax.set_xlabel("x (MNI)")
    ax.set_ylabel("y (MNI)")
    ax.set_zlabel("z (MNI)")

    pval_str = "n/a" if pval is None else (f"{pval:.3g}" if pval >= 0.001 else "<0.001")
    ax.set_title(
        f"{title_prefix}\n"
        f"edges: {len(ind_i)}, nodes: {len(touched)}, p-value: {pval_str}"
    )
    return fig
