"""Halo catalog I/O.

The TNG group file used by the spin pipeline is whitespace-separated::

    id  Mhalo  x  y  z  vx  vy  vz

Mhalo is in units of 1e10 Msun/h. Positions are comoving Mpc/h.
Velocities are the same peculiar-velocity unit subtracted in cope_TNG_spin.cpp.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Halo:
    id: float
    mvir: float
    x: float
    y: float
    z: float
    vx: float
    vy: float
    vz: float

    @property
    def center(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z], dtype=np.float64)

    @property
    def velocity(self) -> np.ndarray:
        return np.array([self.vx, self.vy, self.vz], dtype=np.float64)


def read_catalog(path: str, max_rows: int | None = None) -> list[Halo]:
    halos: list[Halo] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) < 8:
                continue
            vals = [float(item) for item in parts[:8]]
            halos.append(Halo(*vals))
            if max_rows is not None and len(halos) >= max_rows:
                break
    return halos
