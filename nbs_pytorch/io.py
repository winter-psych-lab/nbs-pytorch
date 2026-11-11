"""Readers for the same data layouts NBSrun.m accepts: a directory of
per-subject text files, a single stacked .mat file, or a plain text matrix.

The original MATLAB UI also accepted a "valid Matlab expression" typed into
a text box; that mode is a GUI convenience and has no equivalent here since
callers of this library pass real numpy/torch arrays directly.
"""
from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np
import scipy.io as sio

from .edges import get_edge_index

PathLike = Union[str, Path]

_MATRIX_SUFFIXES = {".txt", ".csv", ".dat"}


def _first_array_key(data: dict) -> str:
    keys = [k for k in data if not k.startswith("__")]
    for cand in ("y", "connectivity", "matrices", "X", "data"):
        if cand in keys:
            return cand
    if len(keys) == 1:
        return keys[0]
    raise ValueError(f"Ambiguous .mat file, candidate variables: {keys}")


def read_connectivity_matrices(path: PathLike) -> np.ndarray:
    """Returns (n_subjects, N, N)."""
    path = Path(path)
    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.suffix.lower() in _MATRIX_SUFFIXES)
        if not files:
            raise ValueError(f"No matrix files found in {path}")
        return np.stack([np.loadtxt(f) for f in files], axis=0)
    if path.suffix.lower() == ".mat":
        data = sio.loadmat(path)
        arr = np.asarray(data[_first_array_key(data)])
        if arr.ndim != 3:
            raise ValueError(f"Expected a 3D array of connectivity matrices in {path}, got shape {arr.shape}")
        # NBS stores matrices as N x N x subjects; move subject axis to front.
        return np.moveaxis(arr, 2, 0)
    if path.suffix.lower() in _MATRIX_SUFFIXES:
        # One file among several siblings naming a subject's matrix: NBSrun
        # auto-discovers the rest of the directory.
        return read_connectivity_matrices(path.parent)
    raise ValueError(f"Cannot read connectivity matrices from {path}")


def read_design_matrix(path: PathLike) -> np.ndarray:
    path = Path(path)
    if path.suffix.lower() == ".mat":
        data = sio.loadmat(path)
        return np.atleast_2d(np.asarray(data[_first_array_key(data)], dtype=float))
    return np.atleast_2d(np.loadtxt(path, dtype=float))


def read_contrast(path_or_array) -> np.ndarray:
    if isinstance(path_or_array, (str, Path)):
        return np.atleast_1d(np.loadtxt(path_or_array, dtype=float))
    return np.atleast_1d(np.asarray(path_or_array, dtype=float))


def read_node_coor(path: PathLike) -> np.ndarray:
    return np.atleast_2d(np.loadtxt(path, dtype=float))


def read_node_labels(path: PathLike) -> list[str]:
    with open(path, "r") as fh:
        return [line.strip() for line in fh if line.strip()]


def read_exchange(path_or_array) -> np.ndarray:
    if isinstance(path_or_array, (str, Path)):
        return np.atleast_1d(np.loadtxt(path_or_array, dtype=float)).ravel()
    return np.atleast_1d(np.asarray(path_or_array, dtype=float)).ravel()


def vectorize_connectivity(matrices: np.ndarray, directed: bool = False) -> np.ndarray:
    """matrices: (n_subjects, N, N) -> (n_subjects, J) edge matrix, using the
    same canonical edge ordering as nbs_pytorch.edges.get_edge_index.
    """
    n_nodes = matrices.shape[-1]
    edge_index = get_edge_index(n_nodes, directed).numpy()
    return matrices[:, edge_index[:, 0], edge_index[:, 1]]
