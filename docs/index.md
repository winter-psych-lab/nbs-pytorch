# nbs-pytorch

A permutation test for brain connectivity networks, ported from MATLAB to PyTorch.

**nbs-pytorch** reimplements the [Network-Based Statistic](https://www.nitrc.org/projects/nbs/) (NBS v1.2) and its
directed extension, NBSDirected (dNBS v1.0.1) — the MATLAB toolboxes used to find statistically significant
subnetworks in connectome data — as a Python library and CLI, with no MATLAB GUI involved.

The scope is deliberately narrow: match the original algorithms' behaviour as closely as possible — same
permutation scheme, same component definition, same corrected p-values — while vectorizing the permutation loop
itself across a CUDA batch dimension, which the original's sequential `for` loop never does.

!!! note "Not NBS-Predict"
    This project reimplements classic **NBS/dNBS**. It is not a port of **NBS-Predict**, the separate toolbox that
    adds cross-validation / ML-based prediction on top of NBS — that is a different tool with a different scope.

## What was reimplemented

| Original (MATLAB) | Here | Notes |
|---|---|---|
| `NBSglm.m` / `dNBSglm.m` | `nbs_pytorch/glm.py` | Permutation GLM (one-sample / t-test / F-test). Freedman–Lane handling of nuisance regressors, exchange blocks. Vectorized across edges *and* permutations; runs on CPU or CUDA. |
| `get_components.m` / `get_components_dNBS.m` | `nbs_pytorch/components.py` | Connected components via `scipy.sparse.csgraph` — algorithmically equivalent to the original's Dulmage–Mendelsohn decomposition. Kept on the CPU deliberately, see below. |
| `NBSstats.m` / `dNBSstats.m` | `nbs_pytorch/stats.py` | Primary threshold, extent/intensity component size, permutation-based corrected p-values. `directed=True` switches to dNBS's full edge set instead of the upper triangle. |
| `NBSfdr.m` | `nbs_pytorch/fdr.py` | Simes FDR procedure, as an alternative to component formation. |
| `NBSrun.m` (I/O) / `dNBSrun.m` | `nbs_pytorch/io.py` | Reads connectivity matrices (directory or `.mat`), design matrix, contrast, node coordinates/labels, exchange blocks. |
| `NBSrun.m` (control flow) / `dNBSrun.m` | `nbs_pytorch/api.py` (`run_nbs`) | High-level entry point tying I/O, the GLM engine, and component/FDR inference together. |
| `NBSview.m` | `nbs_pytorch/viz.py` | Two static plot styles — 3D scatter and a brain-MIP triptych — in place of the interactive GUI. See [Visualization](visualization.md). |
| `NBS.m`, icons, GUI callbacks | — | Pure MATLAB GUI plumbing — deliberately not reimplemented. |
| "Spatial Pairwise Clustering" | — | Was never implemented in the original either ("SPC not available in v1.2"). |

## Hybrid CPU/GPU pipeline

The permutation GLM — by far the most expensive part — runs fully vectorized on the GPU. The per-permutation
connected-component search stays on the CPU: it's cheap at the network sizes NBS is normally used with (tens to a
few thousand nodes) and doesn't parallelize well on a GPU. A deliberate split, not a limitation.

```mermaid
flowchart LR
    A["Connectivity + design\n(input)"] --> B["GLM permutation engine\nglm.py — GPU, batched"]
    B --> C["Primary threshold\nstats.py — CPU"]
    C --> D["Component search\ncomponents.py — CPU, scipy"]
    D --> E["Corrected p-value\nnull distribution vs. observed size"]
```

Next: [Installation](installation.md){ .md-button .md-button--primary } [Quickstart](quickstart.md){ .md-button }
