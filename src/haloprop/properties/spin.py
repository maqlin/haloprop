"""Bound / unbound occupation and spin profiles."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from haloprop import _native
from haloprop.catalog import Halo
from haloprop.params import Params
from haloprop.properties.common import ensure_index, particle_choice


@dataclass
class SpinProfile:
    n: np.ndarray
    spin: np.ndarray
    vel: np.ndarray
    text: str
    rvir: float
    n_selected: int
    n_bound: int
    n_unbound: int
    radius_comoving: float

    def write(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(self.text)


def compute_spin_profile(
    snapshot,
    halo: Halo,
    rmax: float | None = None,
    nbins: int | None = None,
    particle_mass: float | None = None,
    allow_full_scan: bool = False,
    params: Params | None = None,
    particles_mode: str | None = None,
) -> SpinProfile:
    """Particles inside ``rmax * Rvir``.

    ``bound`` splits each shell into bound and unbound and evaluates the
    potential. ``all`` puts every particle in the first block and skips it.
    ``particle_mass`` defaults to 4.7e7 Msun/h, the literal in cope_TNG_spin.cpp.
    """
    ensure_index(snapshot, allow_full_scan)
    choice = particle_choice(params, particles_mode)
    halo_cfg = params.halo if params is not None else None
    sim = params.simulation if params is not None else None
    rmax_value = halo_cfg.rmax_over_rvir if rmax is None and halo_cfg is not None else (4.0 if rmax is None else rmax)
    nbins_value = halo_cfg.nbins if nbins is None and halo_cfg is not None else (16 if nbins is None else nbins)
    mass = sim.particle_mass_msun_h if particle_mass is None and sim is not None else (
        4.7e7 if particle_mass is None else particle_mass
    )
    header = snapshot.header
    redshift = header.redshift if sim is None or sim.redshift is None else sim.redshift
    omega_m = header.omega_m if sim is None or sim.omega_m is None else sim.omega_m
    box = header.box_mpc_h if sim is None or sim.box_mpc_h is None else sim.box_mpc_h
    rvir = _native.rvir(redshift, omega_m, halo.mvir * 1.0e10)
    radius = rvir * rmax_value * (1.0 + redshift)
    sample = snapshot.query_sphere(np.asarray(halo.center, dtype=np.float64), radius)
    raw = _native.spin_profile(
        sample,
        halo,
        redshift=redshift,
        omega_m=omega_m,
        box=box,
        rmax=rmax_value,
        nbins=nbins_value,
        particle_mass=mass,
        bound_only=(choice == "bound"),
    )
    return SpinProfile(radius_comoving=radius, **raw)
