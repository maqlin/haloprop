"""Velocity anisotropy of bound particles inside Rvir.

The potential is evaluated only to drop particles with ``ke > pe``.
Spin, concentration, and shape are not computed.
"""

from __future__ import annotations

from dataclasses import dataclass

from haloprop import _native
from haloprop.catalog import Halo
from haloprop.params import Params
from haloprop.properties.common import particle_choice, particles, search_radius


@dataclass
class HaloBeta:
    rvir: float
    n_selected: int
    beta: float

    def write(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(f"{self.beta}\n")


def compute_beta(
    snapshot,
    halo: Halo,
    params: Params | None = None,
    rmax: float | None = None,
    particle_mass: float | None = None,
    particles_mode: str | None = None,
    allow_full_scan: bool = False,
) -> HaloBeta:
    """``beta = 1 - (sigma_theta^2 + sigma_phi^2) / (2 sigma_r^2)`` inside Rvir.

    ``bound`` evaluates the potential, because particles outside Rvir enter
    the energy of the particles inside it. ``all`` skips that and keeps
    every particle inside Rvir.
    """
    choice = particle_choice(params, particles_mode)
    radius, rmax_value, redshift, omega_m, box, mass = search_radius(snapshot, halo, params, rmax)
    if particle_mass is not None:
        mass = particle_mass
    sample = particles(snapshot, halo, radius, velocities=True, allow_full_scan=allow_full_scan)
    raw = _native.beta(
        sample, halo, redshift=redshift, omega_m=omega_m, box=box, rmax=rmax_value,
        particle_mass=mass, bound_only=(choice == "bound"),
    )
    return HaloBeta(**raw)
