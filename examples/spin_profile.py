#!/usr/bin/env python3
"""Spin profile for one halo.

Copy config/params.example.json to config/params.json and set paths.
"""

from pathlib import Path

from haloprop import compute_spin_profile, load_params, open_snapshot, read_catalog

params = load_params("config/params.json")
snap = open_snapshot(params)
halo = read_catalog(params.paths.halo_catalog, max_rows=1)[0]
profile = compute_spin_profile(snap, halo, params=params)
print(profile.n_bound, profile.n_unbound, profile.rvir)
out = Path(params.paths.output) if params.paths.output else Path(".")
out.mkdir(parents=True, exist_ok=True)
profile.write(str(out / "halo0_spin.txt"))
