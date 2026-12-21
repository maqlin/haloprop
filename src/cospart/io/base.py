"""Snapshot readers.

A reader only has to expose coordinates and velocities in the units the
kernel expects:

* positions: float32, comoving Mpc/h, wrapped into ``[0, box)``
* velocities: float32, snapshot internal units (TNG/Arepo: km/s / sqrt(a))

The spatial index and the property kernels do not know which simulation
produced those arrays. Colibre needs a new reader, not a new kernel.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SnapshotHeader:
    box_mpc_h: float
    redshift: float
    omega_m: float
    omega_lambda: float
    hubble: float
    particle_mass_msun_h: float
    n_files: int
    n_particles: int


def tng_position_to_mpc(coordinates: np.ndarray) -> np.ndarray:
    """Match the old gadget export: float32(float32(kpc/h) / 1000)."""
    raw = np.asarray(coordinates)
    return np.float32(raw.astype(np.float32, copy=False) / np.float32(1000.0))


def wrap_box(positions: np.ndarray, box: float) -> np.ndarray:
    """Same wrap as ``refine_particle_pos``: into ``[0, box)``."""
    box_f = np.float32(box)
    pos = np.array(positions, dtype=np.float32, copy=True)
    for _ in range(4):
        np.subtract(pos, box_f, out=pos, where=pos >= box_f)
        np.add(pos, box_f, out=pos, where=pos < np.float32(0))
        if not np.any(pos < 0) and not np.any(pos >= box_f):
            break
    return pos
