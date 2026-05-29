# Baseline Models

This directory contains the non-EARTH baseline models adapted from the
EARTH project source tree.

Included models:
- `AR`
- `VAR`
- `cola_gnn`
- `STGCN`

Excluded on purpose:
- `earth_epi`
- CDE / ODE / policy / physics-specific modules

The code keeps the original constructor style from EARTH:
- models accept `args`
- graph models expect `data.m`, `data.d`, `data.adj`, and `data.orig_adj`
- time-series baselines expect `args.window` and `args.horizon`

Example import:

```python
from baseline import AR, VAR, cola_gnn, STGCN
```
