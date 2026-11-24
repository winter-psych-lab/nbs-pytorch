# Benchmarks

`scripts/benchmark_octave.m` / `scripts/benchmark_python.py` time the same analysis (SchizophreniaExample, t-test,
contrast `[-1, 1]`, threshold 3.1, alpha 0.05, 5000 permutations) on the original `NBSglm.m`/`NBSstats.m` (run
headlessly under GNU Octave, no MATLAB license available) versus this reimplementation:

| Implementation | GLM/permutation step | Component search | Total |
|---|---|---|---|
| Original (Octave, sequential loop) | 58.5 s | 24.0 s | 82.5 s |
| Reimplementation (PyTorch, CPU) | 1.43 s | 1.30 s | 2.73 s |
| Reimplementation (PyTorch, CUDA) | 0.16 s | 1.30 s | 1.46 s |

The original's permutation loop in `NBSglm.m` is a plain sequential `for`, not `parfor` — only the per-permutation
GLM fit is vectorized across edges, not across permutations. This reimplementation additionally batches the
permutation dimension itself (batched tensor ops), which is the main source of the ~56x speedup — not just a
faster interpreter.

!!! note "The bottleneck shifts on GPU"
    On CUDA, the GLM step shrinks to near-nothing (0.16 s) and component search — still CPU-bound by design, see
    [Hybrid CPU/GPU pipeline](index.md#hybrid-cpugpu-pipeline) — becomes the dominant cost (1.30 s of the 1.46 s
    total).
