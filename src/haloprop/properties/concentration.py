"""Concentration ``c_vmax`` from the binned circular-velocity peak.

Only positions inside Rvir are read. There is no tree and no potential,
and no spin, shape, or beta.
"""

from __future__ import annotations

from dataclasses import dataclass

from haloprop import _native
from haloprop.catalog import Halo
from haloprop.params import Params
from haloprop.properties.common import cosmology, particles


@dataclass
class Concentration:
    rvir: float
    n_selected: int
    cvmax: float

    def write(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(f"{self.cvmax}\n")


def compute_concentration(
    snapshot,
    halo: Halo,
    params: Params | None = None,
    particle_mass: float | None = None,
    allow_full_scan: bool = False,
) -> Concentration:
    redshift, omega_m, box, mass = cosmology(snapshot, params)
    if particle_mass is not None:
        mass = particle_mass
    rvir = _native.rvir(redshift, omega_m, halo.mvir * 1.0e10)
    radius = rvir * (1.0 + redshift)
    sample = particles(snapshot, halo, radius, velocities=False, allow_full_scan=allow_full_scan)
    raw = _native.concentration(
        sample["pos"], halo, redshift=redshift, omega_m=omega_m, box=box, particle_mass=mass,
    )
    return Concentration(**raw)
