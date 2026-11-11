"""Permutation-based GLM inference, vectorized across edges *and* across
permutations in PyTorch so the whole thing can run on a GPU.

Reimplements NBSglm.m / dNBSglm.m (NBS v1.2 / NBSDirected v1.0.1):
  - one-sample / t-test / F-test
  - Freedman & Lane (2001) handling of nuisance regressors (contrast == 0)
  - optional exchangeability blocks for repeated-measures designs
  - the same permutation sequence is reused for every edge within one
    permutation draw (required for valid component-level inference later)

Key departure from the MATLAB code (behaviourally identical, much faster):
the design matrix X never changes across permutations, so its (pseudo-)
inverse is computed once and reused as a matrix multiply per permutation
batch instead of re-solving a least-squares problem every iteration.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import torch

TestType = Literal["onesample", "ttest", "ftest"]


@dataclass
class GLMConfig:
    X: torch.Tensor          # (n, p) design matrix
    y: torch.Tensor          # (n, M) one dependent variable per edge
    contrast: torch.Tensor   # (p,) contrast vector, exactly one contrast
    test: TestType
    n_perms: int
    exchange: Optional[torch.Tensor] = None  # (n,) exchange-block ids

    def to(self, device: torch.device, dtype: torch.dtype = torch.float32) -> "GLMConfig":
        return GLMConfig(
            X=self.X.to(device=device, dtype=dtype),
            y=self.y.to(device=device, dtype=dtype),
            contrast=self.contrast.to(device=device, dtype=dtype),
            test=self.test,
            n_perms=self.n_perms,
            exchange=None if self.exchange is None else self.exchange.to(device),
        )


def _build_blocks(exchange: torch.Tensor) -> torch.Tensor:
    """Return blk_ind: (n_blks, sz_blk) long tensor of original row indices
    per exchange block. Raises if blocks are not all the same size, mirroring
    NBSrun's read_exchange validation.
    """
    n = exchange.shape[0]
    blocks = torch.unique(exchange)
    n_blks = blocks.numel()
    if n % n_blks != 0:
        raise ValueError("Exchange blocks must all be the same size")
    sz_blk = n // n_blks
    blk_ind = torch.stack([(exchange == b).nonzero(as_tuple=True)[0] for b in blocks])
    if blk_ind.shape != (n_blks, sz_blk):
        raise ValueError("Exchange blocks must all be the same size")
    return blk_ind


def _generate_permutations(
    count: int,
    n: int,
    include_identity_first: bool,
    blk_ind: Optional[torch.Tensor],
    device: torch.device,
    generator: Optional[torch.Generator],
) -> torch.Tensor:
    """Return idx_perm: (count, n) long tensor, row c giving a permutation of
    0..n-1. If include_identity_first, row 0 is the identity (the unpermuted
    observed statistic).
    """
    kwargs = {"generator": generator} if generator is not None else {}
    if blk_ind is None:
        rand = torch.rand(count, n, device=device, **kwargs)
        idx_perm = torch.argsort(rand, dim=1)
    else:
        n_blks, sz_blk = blk_ind.shape
        rand = torch.rand(count, n_blks, sz_blk, device=device, **kwargs)
        block_perm = torch.argsort(rand, dim=-1)  # (count, n_blks, sz_blk)
        gathered = blk_ind.unsqueeze(0).expand(count, -1, -1).gather(2, block_perm)
        flat_idx = blk_ind.reshape(-1)
        idx_perm = torch.empty(count, n, dtype=torch.long, device=device)
        idx_perm[:, flat_idx] = gathered.reshape(count, -1)
    if include_identity_first:
        idx_perm[0] = torch.arange(n, device=device)
    return idx_perm


def _generate_signs(
    count: int, n: int, include_identity_first: bool, device: torch.device,
    generator: Optional[torch.Generator], dtype: torch.dtype,
) -> torch.Tensor:
    kwargs = {"generator": generator} if generator is not None else {}
    rand = torch.rand(count, n, device=device, **kwargs)
    signs = torch.where(rand < 0.5, -torch.ones((), dtype=dtype, device=device), torch.ones((), dtype=dtype, device=device))
    if include_identity_first:
        signs[0] = 1.0
    return signs


def _auto_batch_size(n: int, M: int, p: int, itemsize: int, device: torch.device, n_perms_plus_one: int) -> int:
    """Pick a permutation batch size that keeps peak memory within a budget,
    so a default call doesn't OOM on small GPUs. A handful of (count, n, M)
    and (count, p, M) tensors coexist per batch (y_perm, base_perm, fitted,
    resid, b_perm, ...); 8x is a conservative multiplier for that overhead.
    """
    bytes_per_perm = (2 * n + p) * M * itemsize * 8
    if device.type == "cuda":
        free_bytes, _ = torch.cuda.mem_get_info(device)
        budget = int(free_bytes * 0.5)
    else:
        budget = 2 * 1024 ** 3  # assume at least 2 GiB of spare host RAM
    batch = max(1, min(n_perms_plus_one, budget // max(bytes_per_perm, 1)))
    return batch


def compute_test_stat(
    cfg: GLMConfig,
    batch_size: Optional[int] = None,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Returns (n_perms + 1, M). Row 0 is the observed statistic, rows 1.. are
    draws from the permutation null. Same semantics as NBSglm/dNBSglm.
    """
    X, y, contrast = cfg.X, cfg.y, cfg.contrast
    device, dtype = X.device, X.dtype
    n, p = X.shape
    M = y.shape[1]
    K = cfg.n_perms

    ind_nuisance = (contrast == 0).nonzero(as_tuple=True)[0]
    has_nuisance = ind_nuisance.numel() > 0

    pinv_X = torch.linalg.pinv(X)  # (p, n)

    if has_nuisance:
        Xn = X[:, ind_nuisance]
        pinv_Xn = torch.linalg.pinv(Xn)
        b_n = pinv_Xn @ y            # (q, M)
        nuisance_fit = Xn @ b_n      # (n, M)
        base = y - nuisance_fit      # residuals to be permuted
    else:
        base = y

    if cfg.test == "ttest":
        xtx_pinv = torch.linalg.pinv(X.T @ X)
        c_cov_c = contrast @ xtx_pinv @ contrast  # scalar

    v = None
    pinv_Xnew = None
    X_new = None
    if cfg.test == "ftest":
        n_contrast = int((contrast != 0).sum().item())
        if has_nuisance:
            ones = torch.ones(n, 1, dtype=dtype, device=device)
            X_full = torch.cat([ones, Xn], dim=1)
            rank_full = torch.linalg.matrix_rank(X_full)
            if rank_full < X_full.shape[1]:
                X_new = Xn
                v = n_contrast
            else:
                X_new = X_full
                v = n_contrast - 1
            pinv_Xnew = torch.linalg.pinv(X_new)
        else:
            v = p - 1

    blk_ind = _build_blocks(cfg.exchange) if cfg.exchange is not None else None

    out = torch.empty(K + 1, M, dtype=dtype, device=device)
    bs = batch_size or _auto_batch_size(n, M, p, out.element_size(), device, K + 1)
    start = 0
    while start < K + 1:
        end = min(start + bs, K + 1)
        count = end - start
        first = start == 0

        idx_perm = _generate_permutations(count, n, first, blk_ind, device, generator)
        base_perm = base[idx_perm]  # (count, n, M)

        if has_nuisance:
            y_perm = base_perm + nuisance_fit.unsqueeze(0)
        else:
            y_perm = base_perm

        if cfg.test == "onesample":
            signs = _generate_signs(count, n, first, device, generator, dtype)
            stat = (y_perm * signs.unsqueeze(-1)).mean(dim=1)
        else:
            b_perm = torch.einsum("pn,cnm->cpm", pinv_X, y_perm)
            fitted = torch.einsum("np,cpm->cnm", X, b_perm)
            resid = y_perm - fitted
            sse = (resid ** 2).sum(dim=1)  # (count, M)

            if cfg.test == "ttest":
                mse = sse / (n - p)
                se = torch.sqrt(mse * c_cov_c)
                num = torch.einsum("p,cpm->cm", contrast, b_perm)
                stat = num / se
            else:  # ftest
                mean_y = y_perm.mean(dim=1, keepdim=True)
                ssr = ((fitted - mean_y) ** 2).sum(dim=1)
                if not has_nuisance:
                    stat = (ssr / (p - 1)) / (sse / (n - p))
                else:
                    b_red = torch.einsum("qn,cnm->cqm", pinv_Xnew, y_perm)
                    fitted_red = torch.einsum("nq,cqm->cnm", X_new, b_red)
                    ssr_red = ((fitted_red - mean_y) ** 2).sum(dim=1)
                    stat = ((ssr - ssr_red) / v) / (sse / (n - p))

        out[start:end] = stat
        start = end

    out = torch.nan_to_num(out, nan=0.0)
    return out
