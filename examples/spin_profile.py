#!/usr/bin/env python3
"""Minimal spin-profile example. Edit the three paths, then run this file.

Building the block index is a separate one-time read of every dark-matter
coordinate: scripts/build_block_index.py
"""

from haloprop import TNGSnapshot, compute_spin_profile, read_catalog

snap = TNGSnapshot("/path/to/TNG", snap=99)
snap.attach_index("/path/to/snap99_block_index.npz")
halo = read_catalog("/path/to/halo_catalog.txt", max_rows=1)[0]
profile = compute_spin_profile(snap, halo, rmax=4.0, nbins=16)
print(profile.n_bound, profile.n_unbound, profile.rvir)
profile.write("halo0.txt")
