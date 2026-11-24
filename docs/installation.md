# Installation

```bash
pip install -e .
```

Depends on `torch`, `numpy`, `scipy` (see `pyproject.toml`). Add the `viz` extra for the plotting functions, which
need `matplotlib`:

```bash
pip install -e ".[viz]"
```

## NixOS

PyTorch's pip wheels bundle their own CUDA libraries but still load `libstdc++.so.6` / `libz.so.1` from the system
and `libcuda.so` from the driver at runtime. If `torch.cuda.is_available()` returns `False` or the import fails,
point `nix-ld` at its compatibility directory:

```bash
export LD_LIBRARY_PATH=$(find /nix/store -maxdepth 1 -iname "*ld-library-path*")/share/nix-ld/lib
```
