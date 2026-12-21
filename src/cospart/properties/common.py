"""Snapshot lookup shared by the separate property functions."""

from __future__ import annotations

import numpy as np

from cospart import _native
from cospart.params import Params


def ensure_index(snapshot, allow_full_scan: bool) -> None:
    if getattr(snapshot, "cell_index", None) is not None or snapshot.index is not None:
        return
    if not allow_full_scan:
        raise RuntimeError(
            "No block index or cell-segment index is attached. Building one "
            "(or scanning the full snapshot) reads every dark-matter coordinate once. "
            "Submit jobs/qsub_build_cell_segments.sh and pass allow_full_scan=True only for a batch job."
        )


def cosmology(snapshot, params: Params | None):
    sim = params.simulation if params is not None else None
    header = snapshot.header
    redshift = header.redshift if sim is None or sim.redshift is None else sim.redshift
    omega_m = header.omega_m if sim is None or sim.omega_m is None else sim.omega_m
    box = header.box_mpc_h if sim is None or sim.box_mpc_h is None else sim.box_mpc_h
    mass = sim.particle_mass_msun_h if sim is not None else 4.7e7
    return redshift, omega_m, box, mass


def particles(snapshot, halo, radius: float, *, velocities: bool, allow_full_scan: bool):
    ensure_index(snapshot, allow_full_scan)
    return snapshot.query_sphere(np.asarray(halo.center, dtype=np.float64), radius, velocities=velocities)


def require_velocity(sample: dict, quantity: str) -> None:
    """Raise when a quantity needs velocities and the sample has none."""
    if sample.get("vel") is None:
        raise ValueError(f"{quantity} requires sample['vel']")


def particle_choice(params: Params | None, particles: str | None = None) -> str:
    """``bound`` keeps only bound particles and evaluates energy. ``all`` does not."""
    if particles is not None:
        choice = particles
    elif params is not None:
        choice = params.halo.particles
    else:
        choice = "bound"
    if choice not in ("bound", "all"):
        raise ValueError("halo.particles must be 'bound' or 'all'")
    return choice


def search_radius(snapshot, halo, params: Params | None, rmax: float | None):
    """Comoving search radius ``Rvir * rmax * (1 + z)`` and the cosmology used."""
    redshift, omega_m, box, mass = cosmology(snapshot, params)
    halo_cfg = params.halo if params is not None else None
    rmax_value = halo_cfg.rmax_over_rvir if rmax is None and halo_cfg is not None else (4.0 if rmax is None else rmax)
    rvir = _native.rvir(redshift, omega_m, halo.mvir * 1.0e10)
    return rvir * rmax_value * (1.0 + redshift), rmax_value, redshift, omega_m, box, mass
