"""Command-line entry point, usable as a drop-in command-line equivalent of
the NBS GUI (compare NBSrun.m's own "Remarks" about scripted use).

Example (schizophrenia example data bundled with the original NBS release):

    python -m nbs_pytorch.cli \\
        --connectivity SchizophreniaExample/matrices \\
        --design SchizophreniaExample/designMatrix.txt \\
        --contrast -1 1 \\
        --test ttest --thresh 3.1 --alpha 0.05 --perms 5000 \\
        --node-coor SchizophreniaExample/COG.txt \\
        --node-label SchizophreniaExample/nodeLabels.txt \\
        --out result.npz
"""
from __future__ import annotations

import argparse
import sys

import numpy as np

from .api import run_nbs


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="nbs-pytorch", description="Network-Based Statistic (PyTorch/CUDA)")
    p.add_argument("--connectivity", required=True, help="Directory of per-subject matrices, or a .mat file")
    p.add_argument("--design", required=True, help="Design matrix text or .mat file")
    p.add_argument("--contrast", required=True, nargs="+", type=float, help="Contrast vector, e.g. --contrast -1 1")
    p.add_argument("--test", choices=["onesample", "ttest", "ftest"], default="ttest")
    p.add_argument("--method", choices=["nbs", "fdr"], default="nbs")
    p.add_argument("--thresh", type=float, default=3.1)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--perms", type=int, default=5000)
    p.add_argument("--size", choices=["extent", "intensity"], default="extent")
    p.add_argument("--exchange", default=None, help="Optional exchange-block file")
    p.add_argument("--directed", action="store_true", help="Treat connectivity as directed (dNBS)")
    p.add_argument("--node-coor", default=None)
    p.add_argument("--node-label", default=None)
    p.add_argument("--device", default=None, help="'cuda', 'cpu', or omit for auto")
    p.add_argument("--perm-batch-size", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--out", default=None, help="Save results to this .npz path")
    p.add_argument(
        "--plot", default=None,
        help="Save a network plot (requires --node-coor and the 'viz' extra, i.e. matplotlib) to this image path. "
             "For method=nbs, plots the most significant component; for method=fdr, the FDR-surviving edge set.",
    )
    p.add_argument(
        "--plot-style", choices=["3d", "mip"], default="3d",
        help="'3d': interactive-friendly 3D scatter/line view (default). "
             "'mip': reproduces NBSview.m's three-view brain MIP background and pixel layout.",
    )
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    result = run_nbs(
        connectivity=args.connectivity,
        design=args.design,
        contrast=args.contrast,
        test=args.test,
        thresh=args.thresh,
        alpha=args.alpha,
        n_perms=args.perms,
        size_measure=args.size,
        method=args.method,
        exchange=args.exchange,
        directed=args.directed,
        node_coor=args.node_coor,
        node_label=args.node_label,
        device=args.device,
        perm_batch_size=args.perm_batch_size,
        seed=args.seed,
    )

    if result.method == "nbs":
        print(f"Found {result.n_components} significant component(s) at alpha={args.alpha}")
        for i, (comp, pval) in enumerate(zip(result.components, result.pvals)):
            n_sig_edges = int(comp.adjacency.sum())
            print(f"  component {i}: size={comp.size:g} edges={n_sig_edges} p={pval:.4g}")
    else:
        n_sig = 0 if result.fdr_adjacency is None else int(result.fdr_adjacency.sum() // (1 if args.directed else 2))
        print(f"FDR: {n_sig} significant edge(s) at alpha={args.alpha}")

    if args.out:
        save_kwargs = dict(
            test_stat_matrix=result.test_stat_matrix,
            method=result.method,
            n_nodes=result.n_nodes,
            directed=result.directed,
            pvals=np.asarray(result.pvals, dtype=float),
        )
        if result.method == "nbs":
            save_kwargs["component_adjacency"] = np.stack([c.adjacency for c in result.components], axis=0) \
                if result.components else np.zeros((0, result.n_nodes, result.n_nodes), dtype=bool)
            save_kwargs["component_sizes"] = np.asarray([c.size for c in result.components], dtype=float)
            if result.null_dist is not None:
                save_kwargs["null_dist"] = result.null_dist
        else:
            save_kwargs["fdr_adjacency"] = result.fdr_adjacency if result.fdr_adjacency is not None else \
                np.zeros((result.n_nodes, result.n_nodes), dtype=bool)
        np.savez(args.out, **save_kwargs)
        print(f"Saved results to {args.out}")

    if args.plot:
        from . import viz

        if result.node_coor is None:
            print("Cannot plot: no node coordinates (--node-coor was not provided or could not be read)")
        elif result.method == "nbs" and not result.components:
            print("Cannot plot: no significant components to display")
        elif result.method == "fdr" and result.fdr_adjacency is None:
            print("Cannot plot: no edges survived FDR correction")
        else:
            if args.plot_style == "mip":
                fig = viz.plot_mip_triptych(result) if result.method == "nbs" else viz.plot_fdr_mip_triptych(result)
            else:
                fig = viz.plot_component(result) if result.method == "nbs" else viz.plot_fdr_network(result)
            fig.savefig(args.plot, dpi=150, bbox_inches="tight")
            print(f"Saved network plot to {args.plot}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
