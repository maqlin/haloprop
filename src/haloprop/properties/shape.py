"""Halo shape from the reduced inertia tensor of bound particles.

The potential is evaluated only to drop particles with ``pe < ke``.
Spin, concentration, and beta are not computed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from haloprop import _native
from haloprop.catalog import Halo
from haloprop.params import Params
from haloprop.properties.common import particle_choice, particles, search_radius


@dataclass
class HaloShape:
    mvir: float
    rvir: float
    n_selected: int
    alen: float
    blen: float
    clen: float
    a_axis: np.ndarray
    b_axis: np.ndarray
    c_axis: np.ndarray

    def write(self, path: str) -> None:
        axis = " ".join(str(value) for value in self.a_axis)
        line = f"{self.mvir} {self.alen} {self.blen} {self.clen} {axis}\n"
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(line)


def compute_shape(
    snapshot,
    halo: Halo,
    params: Params | None = None,
    rmax: float | None = None,
    particle_mass: float | None = None,
    shape_radius: float | None = None,
    shape_iterations: int | None = None,
    particles_mode: str | None = None,
    allow_full_scan: bool = False,
) -> HaloShape:
    """Axis lengths and axes inside ``shape_radius * Rvir``.

    ``particles_mode`` is ``bound`` or ``all`` and overrides ``halo.particles``.
    ``bound`` drops particles with ``pe < ke`` and evaluates the potential.
    ``all`` uses every particle in the radial range and skips that step.
    """
    choice = particle_choice(params, particles_mode)
    radius, rmax_value, redshift, omega_m, box, mass = search_radius(snapshot, halo, params, rmax)
    if particle_mass is not None:
        mass = particle_mass
    halo_cfg = params.halo if params is not None else None
    shape_r = halo_cfg.shape_radius_over_rvir if shape_radius is None and halo_cfg is not None else (
        1.0 if shape_radius is None else shape_radius
    )
    shape_n = halo_cfg.shape_iterations if shape_iterations is None and halo_cfg is not None else (
        50 if shape_iterations is None else shape_iterations
    )
    sample = particles(
        snapshot, halo, radius, velocities=(choice == "bound"), allow_full_scan=allow_full_scan,
    )
    raw = _native.shape(
        sample, halo, redshift=redshift, omega_m=omega_m, box=box, rmax=rmax_value,
        particle_mass=mass, shape_radius=shape_r, shape_iterations=shape_n,
        bound_only=(choice == "bound"),
    )
    return HaloShape(mvir=float(halo.mvir), **raw)
