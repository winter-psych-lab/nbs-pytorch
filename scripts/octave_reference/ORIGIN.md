These three files are copied unmodified from the original Network-Based Statistic toolbox (NBS v1.2,
Zalesky, Fornito & Bullmore), distributed from <https://www.nitrc.org/projects/nbs/> under the GNU General
Public License v3 (see `ReadMe.txt` / `help/licenceGNU.txt` in the original NBS1.2 release):

- `NBSglm.m` — permutation-based GLM inference
- `NBSstats.m` — primary thresholding, network-component extraction, corrected p-values
- `get_components.m` (J. Goñi, University of Navarra and Indiana University, 2009/2011) — connected components,
  used internally by `NBSstats.m`

Copyright (C) 2012 A. Zalesky (azalesky@unimelb.edu.au). Licensed under the GNU GPL v3 or later; see
<https://www.gnu.org/licenses/>.

Vendored here (rather than relying on a fresh NITRC download at CI time) so `scripts/generate_octave_reference.m`
can run the actual original implementation headlessly under GNU Octave in GitHub Actions, with no dependency on
the gitignored, locally-downloaded `nbs-current/` checkout. Used by `.github/workflows/tests.yml`'s
`octave-cross-check` job to regenerate the reference outputs on every push and verify they still agree with both
the checked-in fixtures (`tests/fixtures/octave_reference/`) and the PyTorch reimplementation
(`tests/test_octave_reference.py`).
