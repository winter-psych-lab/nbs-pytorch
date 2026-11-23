# nbs-pytorch

PyTorch/CUDA reimplementation of the [Network-Based Statistic](https://www.nitrc.org/projects/nbs/) (NBS v1.2) and
its directed extension [NBSDirected](https://www.nitrc.org/projects/nbs/) (dNBS v1.0.1), without the MATLAB GUI —
as a Python library and CLI. The originals are kept for reference under `nbs-current/`.

## What was reimplemented

| Original (MATLAB)                      | Here                                | Notes |
|-----------------------------------------|--------------------------------------|-----------|
| `NBSglm.m` / `dNBSglm.m`                 | `nbs_pytorch/glm.py`                | Permutation GLM (one-sample/t-test/F-test), Freedman-Lane handling of nuisance regressors, exchange blocks. Vectorized across edges *and* permutations (batch dimension), runs on CPU/CUDA. |
| `get_components.m` / `get_components_dNBS.m` | `nbs_pytorch/components.py`     | Connected components via `scipy.sparse.csgraph` (algorithmically equivalent to the original's Dulmage-Mendelsohn decomposition). Deliberately kept on the CPU (see below). |
| `NBSstats.m` / `dNBSstats.m`             | `nbs_pytorch/stats.py`              | Primary threshold, extent/intensity component size, permutation-based corrected p-values. `directed=True` switches to dNBS behaviour (all directed edges instead of only the upper triangle). |
| `NBSfdr.m`                               | `nbs_pytorch/fdr.py`                | Simes FDR procedure as an alternative to component formation. |
| `NBSrun.m` (I/O part) / `dNBSrun.m`      | `nbs_pytorch/io.py`                 | Reading connectivity matrices (directory, `.mat`), design matrix, contrast, node coordinates/labels, exchange blocks. |
| `NBSrun.m` (control flow) / `dNBSrun.m` | `nbs_pytorch/api.py` (`run_nbs`)    | High-level entry point tying everything together. |
| `NBSview.m`                               | `nbs_pytorch/viz.py`                | Renders the same information (node positions, significant edges, test statistic, p-value) as a static 3D matplotlib plot. Not a pixel-identical or interactive reproduction — no SPM maximum-intensity-projection brain background, no click-to-inspect, no toggling node/line size at runtime. See limitations below. |
| `NBS.m`, icons, GUI callbacks            | —                                   | Deliberately not reimplemented (pure MATLAB GUI, see project decision). |
| "Spatial Pairwise Clustering (SPC)"      | —                                   | Was never implemented in the original either (`"SPC not available in v1.2"`). |

**Hybrid CPU/GPU design:** The GLM / permutation statistic (by far the most expensive part) runs fully vectorized on
the GPU. The connected-component search per permutation stays on the CPU (`scipy`), since it's cheap anyway at the
network sizes NBS is normally used with (tens to a few thousand nodes) and doesn't parallelize well on a GPU — this
was a deliberate design decision, not a limitation.

## Installation

```bash
pip install -e .
```

Dependencies: `torch`, `numpy`, `scipy` (see `pyproject.toml`).

### Note for NixOS

PyTorch's pip wheels bundle their own CUDA libraries, but still load `libstdc++.so.6` / `libz.so.1` from the system
and `libcuda.so` from the driver at runtime. If `torch.cuda.is_available()` returns `False` or the import fails, the
`nix-ld` compatibility directory usually helps:

```bash
export LD_LIBRARY_PATH=$(find /nix/store -maxdepth 1 -iname "*ld-library-path*")/share/nix-ld/lib
```

## Usage

### Python API

```python
from nbs_pytorch import run_nbs

result = run_nbs(
    connectivity="SchizophreniaExample/matrices",   # directory of subjectNN.txt, or .mat, or ndarray
    design="SchizophreniaExample/designMatrix.txt",
    contrast=[-1, 1],
    test="ttest",          # 'onesample' | 'ttest' | 'ftest'
    thresh=3.1,
    alpha=0.05,
    n_perms=5000,
    size_measure="extent", # 'extent' | 'intensity'
    method="nbs",          # 'nbs' | 'fdr'
    device="cuda",         # or 'cpu'; default: cuda if available
    seed=0,
)

for comp, pval in zip(result.components, result.pvals):
    print(comp.adjacency.sum(), pval)
```

Directed networks (dNBS equivalent): pass `directed=True`.

### CLI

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

Automatically batched when GPU memory is tight (many permutations × many edges); `--perm-batch-size` allows manual
control. Pass `--plot result.png` (requires the `viz` extra, i.e. `pip install -e ".[viz]"`) to additionally save a
static network plot of the most significant component (method=nbs) or FDR-surviving edges (method=fdr) — requires
`--node-coor`.

### Visualization (NBSview.m equivalent)

```python
from nbs_pytorch import run_nbs
from nbs_pytorch import viz

result = run_nbs(..., node_coor="SchizophreniaExample/COG.txt", node_label="SchizophreniaExample/nodeLabels.txt")
fig = viz.plot_component(result, component_index=0)
fig.savefig("network.png")
```

This draws the same underlying information NBSview.m shows when a network is selected (node positions from MNI
coordinates, significant edges, edge count, node count, p-value) as a static 3D matplotlib figure, instead of
NBSview.m's interactive GUI with an SPM brain background image in three anatomical views. Nodes with no incident
significant edge are hidden, matching the original's `draw_nodes` behaviour.

## Benchmarks

`scripts/benchmark_octave.m` / `scripts/benchmark_python.py` time the same analysis (SchizophreniaExample, t-test,
contrast `[-1, 1]`, threshold 3.1, alpha 0.05, 5000 permutations) on the original `NBSglm.m`/`NBSstats.m` (run
headlessly under GNU Octave, no MATLAB license available on this machine) versus this reimplementation:

| Implementation                          | GLM/permutation step | Component search | Total |
|------------------------------------------|----------------------|-------------------|-------|
| Original (Octave, sequential loop)       | 58.5 s                | 24.0 s             | 82.5 s |
| Reimplementation (PyTorch, CPU)           | 1.43 s                 | 1.30 s             | 2.73 s |
| Reimplementation (PyTorch, CUDA)          | 0.16 s                 | 1.30 s             | 1.46 s |

The original's permutation loop in `NBSglm.m` is a plain sequential `for`, not `parfor` — only the per-permutation
GLM fit is vectorized across edges, not the permutation dimension itself. This reimplementation additionally
vectorizes across permutations (batched tensor ops), which is the main reason for the speedup; it isn't just a
faster interpreter.

## Tests

```bash
pytest
```

Validated against:
- analytically known formulas (`scipy.stats.ttest_ind`, `scipy.stats.f_oneway`, manual OLS derivation) for the
  unpermuted statistic,
- simulated data with a planted significant subnetwork (NBS/dNBS/FDR must find it),
- the bundled schizophrenia example dataset (`nbs-current/.../SchizophreniaExample`),
- agreement of the observed test statistic between CPU and CUDA execution (skips itself without a GPU),
- **the original itself**: `tests/test_octave_reference.py` compares against an actual run of
  `NBSglm.m`/`NBSstats.m` under GNU Octave (see `scripts/generate_octave_reference.m`) on the same data. The
  unpermuted test statistic matches exactly up to floating-point rounding, and the detected network component
  (40 edges) is the exact same edge set. The corrected p-values differ slightly (0.035 Octave vs. ~0.04 here),
  since both implementations draw independent random permutations — but both reach the same significance
  conclusion at alpha=0.05.

No real MATLAB available on this machine; the reference run uses GNU Octave (largely MATLAB-compatible) on the
unmodified original code from `nbs-current/`.
