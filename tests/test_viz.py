"""Covers the NBSview.m-equivalent plotting added in nbs_pytorch/viz.py.
Uses matplotlib's headless 'Agg' backend since there's no display here.
"""
import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from nbs_pytorch import run_nbs, viz
from tests.test_stats import _planted_component_data


def _result_with_coordinates(method="nbs", alpha=0.05):
    matrices, X, contrast, n_nodes, effect_nodes = _planted_component_data(seed=5)

    rng = np.random.default_rng(0)
    node_coor = rng.uniform(-50, 50, size=(n_nodes, 3))
    node_label = [f"region_{i}" for i in range(n_nodes)]

    result = run_nbs(
        connectivity=matrices, design=X, contrast=contrast, test="ttest",
        thresh=2.5, alpha=alpha, n_perms=100, method=method, device="cpu", seed=4,
        node_coor=node_coor, node_label=node_label,
    )
    return result, effect_nodes


def test_plot_component_requires_node_coor():
    matrices, X, contrast, n_nodes, _ = _planted_component_data(seed=5)
    result = run_nbs(
        connectivity=matrices, design=X, contrast=contrast, test="ttest",
        thresh=2.5, alpha=0.05, n_perms=50, device="cpu", seed=4,
    )
    with pytest.raises(ValueError, match="node_coor"):
        viz.plot_component(result)


def test_plot_component_draws_expected_number_of_edges():
    result, effect_nodes = _result_with_coordinates()
    assert result.n_components >= 1

    fig = viz.plot_component(result, component_index=0)
    ax = fig.axes[0]

    comp = result.components[0]
    expected_edges = int(comp.adjacency.sum())
    # Each edge is one Line3D artist; nodes are drawn via a single scatter call.
    n_line_artists = sum(1 for line in ax.lines)
    assert n_line_artists == expected_edges

    title = ax.get_title()
    assert f"edges: {expected_edges}" in title
    assert f"{comp.pval:.3g}" in title or "<0.001" in title


def test_plot_fdr_network():
    result, effect_nodes = _result_with_coordinates(method="fdr", alpha=0.3)
    if result.fdr_adjacency is None:
        pytest.skip("No FDR-significant edges for this seed/alpha; non-deterministic by design")

    fig = viz.plot_fdr_network(result)
    ax = fig.axes[0]
    assert "FDR-significant edges" in ax.get_title()


def test_plot_component_wrong_method_raises():
    result, _ = _result_with_coordinates(method="fdr", alpha=0.3)
    with pytest.raises(ValueError, match="method='nbs'"):
        viz.plot_component(result)


def test_mip_background_asset_loads_and_has_expected_shape():
    bg = viz._mip_background_rgb()
    assert bg.ndim == 3 and bg.shape[2] == 3
    # mask_all/grid_all are (400, 364); rot90 swaps the first two axes.
    assert bg.shape[:2] == (364, 400)
    assert np.all((bg >= 0) & (bg <= 1))
    # Only the three palette colors (white, 0.7 gray, 0.4 dark gray) appear.
    unique_colors = {tuple(c) for c in bg.reshape(-1, 3)}
    assert unique_colors <= {(1.0, 1.0, 1.0), (0.7, 0.7, 0.7), (0.4, 0.4, 0.4)}


def test_plot_mip_triptych_requires_node_coor():
    matrices, X, contrast, n_nodes, _ = _planted_component_data(seed=5)
    result = run_nbs(
        connectivity=matrices, design=X, contrast=contrast, test="ttest",
        thresh=2.5, alpha=0.05, n_perms=50, device="cpu", seed=4,
    )
    with pytest.raises(ValueError, match="node_coor"):
        viz.plot_mip_triptych(result)


def test_plot_mip_triptych_draws_each_edge_three_times():
    result, effect_nodes = _result_with_coordinates()
    assert result.n_components >= 1

    fig = viz.plot_mip_triptych(result, component_index=0)
    ax = fig.axes[0]

    comp = result.components[0]
    expected_edges = int(comp.adjacency.sum())
    # Same edge set drawn once per anatomical view (axial, sagittal, coronal).
    n_line_artists = sum(1 for line in ax.lines)
    assert n_line_artists == expected_edges * 3

    title = ax.get_title()
    assert f"edges: {expected_edges}" in title


def test_plot_fdr_mip_triptych_wrong_method_raises():
    result, _ = _result_with_coordinates(method="nbs", alpha=0.05)
    with pytest.raises(ValueError, match="method='fdr'"):
        viz.plot_fdr_mip_triptych(result)


def test_cli_plot_mip_style_writes_image_file(tmp_path):
    from pathlib import Path
    from nbs_pytorch.cli import main

    EXAMPLE_DIR = Path(__file__).resolve().parents[1] / "SchizophreniaExample"
    out_png = tmp_path / "network_mip.png"
    rc = main([
        "--connectivity", str(EXAMPLE_DIR / "matrices"),
        "--design", str(EXAMPLE_DIR / "designMatrix.txt"),
        "--contrast", "-1", "1",
        "--test", "ttest", "--thresh", "3.1", "--alpha", "0.05", "--perms", "50",
        "--node-coor", str(EXAMPLE_DIR / "COG.txt"),
        "--node-label", str(EXAMPLE_DIR / "nodeLabels.txt"),
        "--device", "cpu", "--seed", "0",
        "--plot", str(out_png), "--plot-style", "mip",
    ])
    assert rc == 0
    assert out_png.exists()
    assert out_png.stat().st_size > 0


def test_cli_plot_writes_image_file(tmp_path):
    from pathlib import Path
    from nbs_pytorch.cli import main

    EXAMPLE_DIR = Path(__file__).resolve().parents[1] / "SchizophreniaExample"
    out_png = tmp_path / "network.png"
    rc = main([
        "--connectivity", str(EXAMPLE_DIR / "matrices"),
        "--design", str(EXAMPLE_DIR / "designMatrix.txt"),
        "--contrast", "-1", "1",
        "--test", "ttest", "--thresh", "3.1", "--alpha", "0.05", "--perms", "50",
        "--node-coor", str(EXAMPLE_DIR / "COG.txt"),
        "--node-label", str(EXAMPLE_DIR / "nodeLabels.txt"),
        "--device", "cpu", "--seed", "0",
        "--plot", str(out_png),
    ])
    assert rc == 0
    assert out_png.exists()
    assert out_png.stat().st_size > 0
