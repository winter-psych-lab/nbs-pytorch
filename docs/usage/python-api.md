# Python API

```python
from nbs_pytorch import run_nbs

result = run_nbs(
    connectivity="SchizophreniaExample/matrices",   # dir of subjectNN.txt, .mat, or ndarray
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

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `connectivity` | array / path | — | `(n_subjects, N, N)`, or anything `NBSrun.m` would accept |
| `design`, `contrast` | array / path | — | Design matrix and a single contrast vector, as in `NBSglm` |
| `test` | str | `"ttest"` | `onesample` \| `ttest` \| `ftest` |
| `thresh` | float | `3.1` | Primary statistic threshold — ignored when `method="fdr"` |
| `alpha` | float | `0.05` | Family-wise (nbs) or FDR (fdr) significance level |
| `n_perms` | int | `5000` | Number of permutations |
| `size_measure` | str | `"extent"` | `extent` \| `intensity` — ignored when `method="fdr"` |
| `method` | str | `"nbs"` | `nbs` (components) \| `fdr` (Simes procedure) |
| `exchange` | array / path | `None` | Exchange-block ids for repeated-measures designs |
| `directed` | bool | `False` | `True` = dNBS: all off-diagonal edges, not just the upper triangle |
| `node_coor`, `node_label` | array / path | `None` | Carried through to the result for plotting; unused in computation |
| `device` | str / `torch.device` | auto | CUDA if available, else CPU |
| `perm_batch_size` | int | `None` | Permutations per GPU batch; auto-sized to fit free memory if omitted |
| `seed` | int | `None` | RNG seed for reproducible permutations |

## Result object

`run_nbs` returns an `NBSResult`:

| Field | Meaning |
|---|---|
| `components` | list of `NBSComponent` (method="nbs"), each with `.adjacency`, `.size`, `.pval` |
| `pvals` | corrected p-value per component (or the single FDR p-value) |
| `null_dist` | permutation null distribution of max component size (method="nbs") |
| `fdr_adjacency` | surviving edge adjacency matrix (method="fdr") |
| `test_stat_matrix` | observed `(N, N)` test statistic |
| `n_components` | `len(result.components)` |
