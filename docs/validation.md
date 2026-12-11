# Validation

Validated against:

- analytically known formulas (`scipy.stats.ttest_ind`, `scipy.stats.f_oneway`, manual OLS derivation) for the
  unpermuted statistic,
- simulated data with a planted significant subnetwork (NBS/dNBS/FDR must find it),
- the bundled schizophrenia example dataset (`SchizophreniaExample/`, from the original NBS v1.2 release),
- agreement of the observed test statistic between CPU and CUDA execution (skips itself without a GPU),
- **the original itself**: `tests/test_octave_reference.py` compares against an actual run of
  `NBSglm.m`/`NBSstats.m` under GNU Octave (see `scripts/generate_octave_reference.m`) on the same data.

The unpermuted test statistic matches exactly up to floating-point rounding, and the detected network component
(40 edges) is the exact same edge set. The corrected p-values differ slightly (0.0350 Octave vs. 0.0352 here),
since both implementations draw independent random permutations — but both reach the same significance conclusion
at alpha = 0.05.

No real MATLAB is available on this machine; the reference run uses GNU Octave (largely MATLAB-compatible) on
`scripts/octave_reference/`, an unmodified vendored copy of the original `NBSglm.m`/`NBSstats.m`/`get_components.m`.

## Continuous cross-checking in CI

This comparison isn't just a one-off: `.github/workflows/tests.yml`'s `octave-cross-check` job re-runs the actual
original `NBSglm.m`/`NBSstats.m` under GNU Octave on every push, verifies the fresh output still matches the
checked-in fixtures (`scripts/compare_octave_reference.py`), and then verifies the PyTorch reimplementation agrees
with those same fixtures (`pytest tests/test_octave_reference.py`). A future change that broke agreement between
the two implementations — in either direction — would fail CI rather than silently going unnoticed.

```bash
pytest
```
