# Quickstart

Both examples use the SchizophreniaExample dataset bundled with the original NBS release (`nbs-current/NITRC-multi-file-downloads/NBS1.2/SchizophreniaExample/`). Swap in your own connectivity matrices, design matrix, and contrast to run on real data — the call shape stays the same.

## 1. Find a significant subnetwork (NBS)

The classic case: undirected connectivity, a two-sample contrast, permutation-based component inference.

=== "Python"

    ```python
    from nbs_pytorch import run_nbs

    result = run_nbs(
        connectivity="SchizophreniaExample/matrices",
        design="SchizophreniaExample/designMatrix.txt",
        contrast=[-1, 1],
        test="ttest",
        thresh=3.1,
        alpha=0.05,
        n_perms=5000,
        device="cuda",   # falls back to CPU automatically if unavailable
        seed=0,
    )

    for comp, pval in zip(result.components, result.pvals):
        print(f"component: {int(comp.adjacency.sum())} edges, p={pval:.4g}")
    ```

=== "CLI"

    ```bash
    python -m nbs_pytorch.cli \
        --connectivity SchizophreniaExample/matrices \
        --design SchizophreniaExample/designMatrix.txt \
        --contrast -1 1 \
        --test ttest --thresh 3.1 --alpha 0.05 --perms 5000 \
        --device cuda \
        --out result.npz
    ```

**Output:** one or more `NBSComponent` objects, each a connected subnetwork whose extent (or intensity) survived
the permutation null at `alpha=0.05` — the same thing `NBS.m`'s results panel reports.

## 2. Directed networks (dNBS) + a plot

Pass `directed=True` to treat connectivity as asymmetric (dNBS) instead of only using the upper triangle, and add
node coordinates to get a plot out of it.

=== "Python"

    ```python
    from nbs_pytorch import run_nbs, viz

    result = run_nbs(
        connectivity="SchizophreniaExample/matrices",
        design="SchizophreniaExample/designMatrix.txt",
        contrast=[-1, 1],
        test="ttest",
        thresh=3.1,
        directed=True,                                   # dNBS: all off-diagonal edges
        node_coor="SchizophreniaExample/COG.txt",
        node_label="SchizophreniaExample/nodeLabels.txt",
        device="cuda",
        seed=0,
    )

    fig = viz.plot_mip_triptych(result, component_index=0)  # NBSview.m-style brain MIP
    fig.savefig("network_mip.png")
    ```

=== "CLI"

    ```bash
    python -m nbs_pytorch.cli \
        --connectivity SchizophreniaExample/matrices \
        --design SchizophreniaExample/designMatrix.txt \
        --contrast -1 1 \
        --test ttest --thresh 3.1 --directed \
        --node-coor SchizophreniaExample/COG.txt \
        --node-label SchizophreniaExample/nodeLabels.txt \
        --plot network_mip.png --plot-style mip
    ```

**Output:** `network_mip.png`, reproducing `NBSview.m`'s three-view brain maximum-intensity-projection plot for the
most significant directed component. See [Visualization](visualization.md) for the plain 3D-scatter alternative
and the FDR-based variants.

---

Next: the full [Python API reference](usage/python-api.md) or [CLI reference](usage/cli.md).
