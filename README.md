# nbs-pytorch

PyTorch/CUDA-Reimplementierung des [Network-Based Statistic](https://www.nitrc.org/projects/nbs/) (NBS v1.2) und seiner
gerichteten Erweiterung [NBSDirected](https://www.nitrc.org/projects/nbs/) (dNBS v1.0.1), ohne die MATLAB-GUI — als
Python-Bibliothek und CLI. Die Originale liegen zur Referenz unter `nbs-current/`.

## Was reimplementiert wurde

| Original (MATLAB)                      | Hier                                | Bemerkung |
|-----------------------------------------|--------------------------------------|-----------|
| `NBSglm.m` / `dNBSglm.m`                 | `nbs_pytorch/glm.py`                | Permutations-GLM (one-sample/t-test/F-test), Freedman-Lane für Nuisance-Regressoren, Exchange-Blocks. Vektorisiert über Kanten *und* Permutationen (Batch-Dimension), lauffähig auf CPU/CUDA. |
| `get_components.m` / `get_components_dNBS.m` | `nbs_pytorch/components.py`     | Zusammenhangskomponenten via `scipy.sparse.csgraph` (algorithmisch äquivalent zur Dulmage-Mendelsohn-Zerlegung des Originals). Bewusst auf der CPU (siehe unten). |
| `NBSstats.m` / `dNBSstats.m`             | `nbs_pytorch/stats.py`              | Primärer Schwellenwert, Extent/Intensity-Komponentengröße, permutationsbasierte korrigierte p-Werte. `directed=True` schaltet auf das dNBS-Verhalten (alle gerichteten Kanten statt nur oberes Dreieck). |
| `NBSfdr.m`                               | `nbs_pytorch/fdr.py`                | Simes-FDR-Prozedur als Alternative zur Komponentenbildung. |
| `NBSrun.m` (I/O-Teil) / `dNBSrun.m`      | `nbs_pytorch/io.py`                 | Lesen von Konnektivitätsmatrizen (Verzeichnis, `.mat`), Design-Matrix, Kontrast, Node-Koordinaten/-Labels, Exchange-Blocks. |
| `NBSrun.m` (Ablauf) / `dNBSrun.m`        | `nbs_pytorch/api.py` (`run_nbs`)    | High-Level-Einstiegspunkt, der alles verbindet. |
| `NBS.m`, `NBSview.m`, Icons, GUI-Callbacks | —                                 | Bewusst nicht reimplementiert (reine MATLAB-GUI, siehe Projektentscheidung). |
| "Spatial Pairwise Clustering (SPC)"      | —                                   | War auch im Original nicht implementiert (`"SPC not available in v1.2"`). |

**Hybrid-CPU/GPU-Design:** Das GLM/die Permutationsstatistik (der mit Abstand teuerste Teil) läuft vollständig
vektorisiert auf der GPU. Die Zusammenhangskomponentensuche pro Permutation bleibt auf der CPU (`scipy`), da sie bei
den für NBS üblichen Netzwerkgrößen (zehn bis einige tausend Knoten) ohnehin günstig ist und sich schlecht GPU-parallelisieren
lässt — das war eine explizite Entscheidung, keine Einschränkung.

## Installation

```bash
pip install -e .
```

Abhängigkeiten: `torch`, `numpy`, `scipy` (siehe `pyproject.toml`).

### Hinweis für NixOS

Die Pip-Wheels von PyTorch bringen ihre eigenen CUDA-Bibliotheken mit, laden zur Laufzeit aber `libstdc++.so.6` /
`libz.so.1` vom System und `libcuda.so` vom Treiber. Falls `torch.cuda.is_available()` `False` liefert oder der Import
fehlschlägt, hilft z. B. der `nix-ld`-Kompatibilitätsordner:

```bash
export LD_LIBRARY_PATH=$(find /nix/store -maxdepth 1 -iname "*ld-library-path*")/share/nix-ld/lib
```

## Nutzung

### Python-API

```python
from nbs_pytorch import run_nbs

result = run_nbs(
    connectivity="SchizophreniaExample/matrices",   # Verzeichnis mit subjectNN.txt, oder .mat, oder ndarray
    design="SchizophreniaExample/designMatrix.txt",
    contrast=[-1, 1],
    test="ttest",          # 'onesample' | 'ttest' | 'ftest'
    thresh=3.1,
    alpha=0.05,
    n_perms=5000,
    size_measure="extent", # 'extent' | 'intensity'
    method="nbs",          # 'nbs' | 'fdr'
    device="cuda",         # oder 'cpu'; Default: cuda falls verfügbar
    seed=0,
)

for comp, pval in zip(result.components, result.pvals):
    print(comp.adjacency.sum(), pval)
```

Gerichtete Netzwerke (dNBS-Äquivalent): `directed=True` übergeben.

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

Bei knappem GPU-Speicher (viele Permutationen × viele Kanten) automatisch gebatcht; `--perm-batch-size` erlaubt
manuelle Kontrolle.

## Tests

```bash
pytest
```

Validiert wird gegen:
- analytisch bekannte Formeln (`scipy.stats.ttest_ind`, `scipy.stats.f_oneway`, manuelle OLS-Herleitung) für die
  unpermutierte Statistik,
- simulierte Daten mit eingebetztem signifikanten Subnetzwerk (NBS/dNBS/FDR müssen es finden),
- den mitgelieferten Schizophrenie-Beispieldatensatz (`nbs-current/.../SchizophreniaExample`),
- Übereinstimmung der beobachteten Teststatistik zwischen CPU- und CUDA-Ausführung (überspringt sich selbst ohne GPU),
- **dem Original selbst**: `tests/test_octave_reference.py` vergleicht gegen eine echte Ausführung von
  `NBSglm.m`/`NBSstats.m` unter GNU Octave (siehe `scripts/generate_octave_reference.m`) auf denselben Daten. Die
  unpermutierte Teststatistik stimmt bis auf Floating-Point-Rundung exakt überein, und die gefundene
  Netzwerkkomponente (40 Kanten) ist exakt dieselbe Kantenmenge. Die korrigierten p-Werte unterscheiden sich leicht
  (0.035 Octave vs. ~0.04 hier), da beide Implementierungen unabhängige Zufallspermutationen ziehen — beide
  erreichen aber dieselbe Signifikanzaussage bei alpha=0.05.

Kein echtes MATLAB auf diesem System verfügbar; der Referenzlauf nutzt GNU Octave (weitgehend MATLAB-kompatibel) auf
dem unveränderten Original-Code aus `nbs-current/`.
