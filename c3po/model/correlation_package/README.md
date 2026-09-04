# `correlation_cuda` — FlowNet2 correlation op

A CUDA extension providing the FlowNet2-style cost-volume / correlation operator
(`Correlation` in `correlation.py`). It is a build-time dependency of the
`cscdnet` and `cdresnet` entries in `c3po/model/__init__.py`'s `model_dict`
(`c3po/model/cscdnet.py` imports it at two decoder skip levels). No other C-3PO
model needs it.

## Install (editable, matches the vggt-omega baseline convention)

From the vggt-omega repo root:

```bash
pip install -e cd_baselines/C-3PO/c3po/model/correlation_package --no-deps --no-build-isolation
```

- `--no-build-isolation` is **required**: `setup.py` does
  `from torch.utils.cpp_extension import BuildExtension, CUDAExtension` at build
  time, and an isolated PEP 517 build environment has no `torch`.
- `--no-deps` keeps pip from touching the surrounding environment.
- The editable build compiles `correlation_cuda.cpython-*-x86_64-linux-gnu.so`
  **in place** in this directory, so `correlation.py`'s upstream-intended
  `from . import correlation_cuda` resolves (it otherwise falls back to the
  top-level `import correlation_cuda`). Both work.

Built and verified against: **torch 2.11.0+cu128, CUDA 12.8 (nvcc V12.8.93),
gcc 13.3.0, Python 3.12** (conda env `vggt-omega`). A CUDA toolkit whose version
matches torch's `torch.version.cuda`, plus a compatible host compiler, must be on
`PATH` for the build.