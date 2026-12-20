#!/usr/bin/env python3
"""Shape only. Copy config/params.example.json to config/params.json first."""

from pathlib import Path

from haloprop import compute_shape, load_params, open_snapshot, read_catalog

params = load_params("config/params.json")
snap = open_snapshot(params)
halo = read_catalog(params.paths.halo_catalog, max_rows=1)[0]
shape = compute_shape(snap, halo, params=params)
print(shape.alen, shape.blen, shape.clen, shape.a_axis)
out = Path(params.paths.output) if params.paths.output else Path(".")
out.mkdir(parents=True, exist_ok=True)
shape.write(str(out / "halo0_shape.txt"))
