# Command line

```bash
python -m nbs_pytorch.cli \
    --connectivity SchizophreniaExample/matrices \
    --design SchizophreniaExample/designMatrix.txt \
    --contrast -1 1 \
    --test ttest --thresh 3.1 --alpha 0.05 --perms 5000 \
    --node-coor SchizophreniaExample/COG.txt \
    --node-label SchizophreniaExample/nodeLabels.txt \
    --device cuda \
    --out result.npz
```

Automatically batched when GPU memory is tight; `--perm-batch-size` gives manual control. Pass
`--plot result.png` (needs `pip install -e ".[viz]"`) to save a plot of the most significant component — requires
`--node-coor`. `--plot-style mip` switches to the brain-MIP triptych instead of the default 3D view.

## Flags

| Flag | Default | Meaning |
|---|---|---|
| `--connectivity` | required | Directory of per-subject matrices, or a `.mat` file |
| `--design` | required | Design matrix, text or `.mat` |
| `--contrast` | required | e.g. `--contrast -1 1` |
| `--test` | `ttest` | `onesample` \| `ttest` \| `ftest` |
| `--method` | `nbs` | `nbs` \| `fdr` |
| `--thresh` / `--alpha` / `--perms` | `3.1` / `0.05` / `5000` | Primary threshold, significance level, permutation count |
| `--size` | `extent` | `extent` \| `intensity` |
| `--exchange` | none | Optional exchange-block file |
| `--directed` | off | Treat connectivity as directed (dNBS) |
| `--node-coor` / `--node-label` | none | Metadata for plotting |
| `--device` | auto | `cuda`, `cpu`, or omit |
| `--perm-batch-size` / `--seed` | auto / none | Manual batch size; RNG seed |
| `--out` | none | Save results to this `.npz` path |
| `--plot` / `--plot-style` | none / `3d` | Save a network plot; `3d` or `mip` |
