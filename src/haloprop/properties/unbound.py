"""Bound and unbound particle counts inside ``rmax * Rvir``.

This builds the potential and counts ``pe > ke``. It does not accumulate
spin, concentration, shape, or beta.
"""

from __future__ import annotations

from dataclasses import dataclass

from haloprop import _native
from haloprop.catalog import Halo
from haloprop.params import Params
from haloprop.properties.common import particle_choice, particles, search_radius


@dataclass
class UnboundCount:
    rvir: float
    n_selected: int
    n_bound: int
    n_unbound: int

    def write(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(f"{self.n_bound} {self.n_unbound}\n")


def compute_unbound(
    snapshot,
    halo: Halo,
    params: Params | None = None,
    rmax: float | None = None,
    particle_mass: float | None = None,
    particles_mode: str | None = None,
    allow_full_scan: bool = False,
) -> UnboundCount:
    choice = particle_choice(params, particles_mode)
    if choice != "bound":
        raise ValueError("compute_unbound counts the energy split, so halo.particles must be 'bound'")
    radius, rmax_value, redshift, omega_m, box, mass = search_radius(snapshot, halo, params, rmax)
    if particle_mass is not None:
        mass = particle_mass
    sample = particles(snapshot, halo, radius, velocities=True, allow_full_scan=allow_full_scan)
    raw = _native.unbound(
        sample, halo, redshift=redshift, omega_m=omega_m, box=box, rmax=rmax_value,
        particle_mass=mass,
    )
    return UnboundCount(**raw)
