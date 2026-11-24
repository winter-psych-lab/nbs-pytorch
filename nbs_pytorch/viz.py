"""Static network plots, covering the visualization role of NBSview.m.

NBSview.m renders an interactive MATLAB GUI: an SPM maximum-intensity-
projection brain image in three anatomical views (axial/sagittal/coronal),
with nodes placed at their MNI coordinates and significant edges drawn as
lines, plus click-to-inspect callbacks for node labels and edge test
statistics.

Two static alternatives are provided here:
  - plot_component / plot_fdr_network: a 3D scatter/line view of the raw
    MNI coordinates. Easy to orbit interactively in a notebook, but not
    visually similar to NBSview.m's clinical convention.
  - plot_mip_triptych / plot_fdr_mip_triptych: reproduces NBSview.m's
    actual three-view maximum-intensity-projection layout, including its
    brain-silhouette background image and exact per-view pixel offsets
    (origin.axl/sag/cor in NBSview.m's draw_net), so the result is visually
    close to the original (minus interactivity and node-click labels).
    The background pixel data (mask_all/grid_all, originally from an SPM
    MIP in NBS's icons/MIP.mat) is bundled as nbs_pytorch/assets/
    mip_background.npz so this works without nbs-current/ present.
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Optional, Sequence

import numpy as np

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from .api import NBSResult

_ASSET_PATH = Path(__file__).parent / "assets" / "mip_background.npz"
_MIP_PALETTE = np.array([[1.0, 1.0, 1.0], [0.7, 0.7, 0.7], [0.4, 0.4, 0.4]])
# Pixel offsets NBSview.m's draw_net uses to project MNI (x, y, z) mm
# coordinates onto its rotated background bitmap. Empirically calibrated by
# the original authors against that specific bitmap; reused verbatim here.
_MIP_ORIGIN_AXL = (126, 275)
_MIP_ORIGIN_SAG = (126, 111)
_MIP_ORIGIN_COR = (308, 111)

_mip_background_cache: Optional[np.ndarray] = None


def _mip_background_rgb() -> np.ndarray:
    """(rows, cols, 3) RGB background, replicating NBSview.m's:
        img = mask_all + grid_all;
        ind_grid_outside_brain = find(img==2);
        img = img + mask_all;
        img(ind_grid_outside_brain) = 1;
        imagesc(rot90(img));
    (the subsequent 'tmp*0' background-color term in NBSview.m is a no-op
    and is omitted here).
    """
    global _mip_background_cache
    if _mip_background_cache is None:
        data = np.load(_ASSET_PATH)
        mask_all = data["mask_all"].astype(np.int16)
        grid_all = data["grid_all"].astype(np.int16)
        img = mask_all + grid_all
        outside_and_grid = img == 2
        img = img + mask_all
        img[outside_and_grid] = 1
        img = np.rot90(img)
        _mip_background_cache = _MIP_PALETTE[img]
    return _mip_background_cache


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


def plot_mip_triptych(
    result: "NBSResult",
    component_index: int = 0,
    ax: Optional["object"] = None,
    node_color: str = "black",
    edge_color: str = "blue",
    line_width: float = 1.5,
    node_size: float = 25.0,
) -> "Figure":
    """Reproduces NBSview.m's actual display: one significant component
    drawn over its three-view (sagittal/coronal/axial) brain MIP background,
    at the same pixel offsets the original uses. No interactivity and no
    node-click labels (those only appear in NBSview.m's listbox on click).
    """
    if result.node_coor is None:
        raise ValueError("result.node_coor is required to plot a network (pass node_coor= to run_nbs)")

    comp = _resolve_component(result, component_index)
    return _plot_adjacency_mip(
        adjacency=comp.adjacency,
        node_coor=result.node_coor,
        pval=comp.pval,
        title_prefix=f"Component {component_index + 1} of {result.n_components}",
        ax=ax,
        node_color=node_color,
        edge_color=edge_color,
        line_width=line_width,
        node_size=node_size,
    )


def plot_fdr_mip_triptych(
    result: "NBSResult",
    ax: Optional["object"] = None,
    node_color: str = "black",
    edge_color: str = "darkorange",
    line_width: float = 1.5,
    node_size: float = 25.0,
) -> "Figure":
    """MIP-triptych rendering of the edge set surviving FDR correction."""
    if result.method != "fdr":
        raise ValueError("plot_fdr_mip_triptych requires method='fdr' results (use plot_mip_triptych for method='nbs')")
    if result.node_coor is None:
        raise ValueError("result.node_coor is required to plot a network (pass node_coor= to run_nbs)")
    if result.fdr_adjacency is None:
        raise ValueError("No edges survived FDR correction in this result")

    pval = result.pvals[0] if result.pvals else None
    return _plot_adjacency_mip(
        adjacency=result.fdr_adjacency,
        node_coor=result.node_coor,
        pval=pval,
        title_prefix="FDR-significant edges",
        ax=ax,
        node_color=node_color,
        edge_color=edge_color,
        line_width=line_width,
        node_size=node_size,
    )


def _plot_adjacency_mip(
    adjacency: np.ndarray,
    node_coor: np.ndarray,
    pval: Optional[float],
    title_prefix: str,
    ax,
    node_color: str,
    edge_color: str,
    line_width: float,
    node_size: float,
) -> "Figure":
    import matplotlib.pyplot as plt

    adj = np.asarray(adjacency)
    adj = adj | adj.T
    ind_i, ind_j = np.nonzero(np.triu(adj, 1))
    touched = sorted(set(ind_i.tolist()) | set(ind_j.tolist()))

    bg = _mip_background_rgb()
    if ax is None:
        fig, ax = plt.subplots(figsize=(bg.shape[1] / 100, bg.shape[0] / 100), dpi=100)
    else:
        fig = ax.figure
    ax.imshow(bg, origin="upper")
    ax.axis("off")

    x_axl = _MIP_ORIGIN_AXL[0] + node_coor[:, 1]
    y_axl = _MIP_ORIGIN_AXL[1] + node_coor[:, 0]
    x_sag = _MIP_ORIGIN_SAG[0] + node_coor[:, 1]
    y_sag = _MIP_ORIGIN_SAG[1] - node_coor[:, 2]
    x_cor = _MIP_ORIGIN_COR[0] + node_coor[:, 0]
    y_cor = _MIP_ORIGIN_COR[1] - node_coor[:, 2]

    for (xs, ys) in ((x_axl, y_axl), (x_sag, y_sag), (x_cor, y_cor)):
        for i, j in zip(ind_i, ind_j):
            ax.plot([xs[i], xs[j]], [ys[i], ys[j]], color=edge_color, linewidth=line_width, zorder=1)
        if touched:
            ax.scatter(xs[touched], ys[touched], color=node_color, s=node_size, zorder=2)

    pval_str = "n/a" if pval is None else (f"{pval:.3g}" if pval >= 0.001 else "<0.001")
    ax.set_title(f"{title_prefix} - edges: {len(ind_i)}, nodes: {len(touched)}, p-value: {pval_str}")
    return fig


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
