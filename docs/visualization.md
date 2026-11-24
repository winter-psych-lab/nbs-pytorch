# Visualization

NBSview.m equivalent. Two static styles show the same information `NBSview.m` displays for a selected network —
node positions from MNI coordinates, significant edges, edge/node counts, p-value — minus the click-to-inspect
interactivity, which has no meaning for a static image. Both hide nodes with no incident significant edge,
matching the original's `draw_nodes` behaviour.

## `plot_mip_triptych` — the brain-MIP layout

Reproduces `NBSview.m`'s actual three-view (sagittal/coronal/axial) maximum-intensity-projection background and its
exact per-view pixel offsets, so the output is visually close to the original. The background pixel data is
bundled as `nbs_pytorch/assets/mip_background.npz` (extracted once from the original's `icons/MIP.mat`), so this
works standalone without `nbs-current/` present.

## `plot_component` — 3D scatter/line

The raw MNI coordinates as a 3D scatter/line view — easy to orbit interactively in a notebook, but visually unlike
the original.

```python
from nbs_pytorch import run_nbs, viz

result = run_nbs(..., node_coor="SchizophreniaExample/COG.txt", node_label="SchizophreniaExample/nodeLabels.txt")

fig = viz.plot_component(result, component_index=0)      # 3D scatter/line view
fig.savefig("network_3d.png")

fig = viz.plot_mip_triptych(result, component_index=0)   # brain-MIP triptych, NBSview.m-style
fig.savefig("network_mip.png")
```

FDR results (`method="fdr"`) use `plot_fdr_network` / `plot_fdr_mip_triptych` instead.
