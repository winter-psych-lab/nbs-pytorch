"""Benchmark: same analysis as scripts/benchmark_octave.m (SchizophreniaExample,
t-test, contrast=[-1,1], thresh=3.1, alpha=0.05, perms=5000, extent), timed
separately for the GLM/permutation step and the component-search step, on
CPU and (if available) CUDA.
"""
import time
from pathlib import Path

import torch

from nbs_pytorch import io as nbs_io
from nbs_pytorch.glm import GLMConfig, compute_test_stat
from nbs_pytorch.stats import run_nbs_stats

EXAMPLE_DIR = (
    Path(__file__).resolve().parents[1]
    / "nbs-current" / "NITRC-multi-file-downloads" / "NBS1.2" / "SchizophreniaExample"
)

N_PERMS = 5000


def run(device: str):
    conn = nbs_io.read_connectivity_matrices(EXAMPLE_DIR / "matrices")
    X = nbs_io.read_design_matrix(EXAMPLE_DIR / "designMatrix.txt")
    y = nbs_io.vectorize_connectivity(conn, directed=False)
    n_nodes = conn.shape[-1]

    dev = torch.device(device)
    cfg = GLMConfig(
        X=torch.as_tensor(X, dtype=torch.float32),
        y=torch.as_tensor(y, dtype=torch.float32),
        contrast=torch.as_tensor([-1, 1], dtype=torch.float32),
        test="ttest",
        n_perms=N_PERMS,
    ).to(dev)

    generator = torch.Generator(device=dev)
    generator.manual_seed(42)

    # Warm-up: first CUDA call pays for context/kernel-cache init, which has
    # nothing to do with the algorithm itself.
    _ = compute_test_stat(cfg, batch_size=10, generator=generator)
    if dev.type == "cuda":
        torch.cuda.synchronize()

    generator.manual_seed(42)
    t0 = time.perf_counter()
    test_stat = compute_test_stat(cfg, generator=generator)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t_glm = time.perf_counter() - t0

    t0 = time.perf_counter()
    result = run_nbs_stats(test_stat, n_nodes, thresh=3.1, alpha=0.05, size_measure="extent")
    t_stats = time.perf_counter() - t0

    print(f"[{device}] compute_test_stat (perms={N_PERMS}, N={n_nodes}): {t_glm:.3f} s")
    print(f"[{device}] run_nbs_stats: {t_stats:.3f} s")
    print(f"[{device}] TOTAL: {t_glm + t_stats:.3f} s")
    print(f"[{device}] n_components={result.n_components}")
    print()


if __name__ == "__main__":
    run("cpu")
    if torch.cuda.is_available():
        run("cuda")
    else:
        print("CUDA not available, skipping GPU benchmark")
