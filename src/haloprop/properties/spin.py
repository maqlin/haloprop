"""Bound / unbound occupation and spin profiles."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from haloprop import _native
from haloprop.catalog import Halo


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
    rmax: float = 4.0,
    nbins: int = 16,
    particle_mass: float = 4.7e7,
    legacy_order: bool = True,
    allow_full_scan: bool = False,
) -> SpinProfile:
    """Particles inside ``rmax * Rvir``, then the cope_TNG_spin energy and spin sums.

    ``particle_mass`` defaults to 4.7e7 Msun/h because that is the literal in
    cope_TNG_spin.cpp. The snapshot header mass is slightly different
    (TNG300-1 is about 4.727e7) and would not reproduce the reference file.
    """
    if snapshot.index is None and not allow_full_scan:
        raise RuntimeError(
            "No block index is attached. Building it (or scanning the full snapshot) "
            "reads every dark-matter coordinate once. Submit jobs/qsub_build_index.sh "
            "and pass allow_full_scan=True only for a batch job."
        )
    header = snapshot.header
    rvir = _native.rvir(header.redshift, header.omega_m, halo.mvir * 1.0e10)
    radius = rvir * rmax * (1.0 + header.redshift)
    sample = snapshot.query_sphere(np.asarray(halo.center, dtype=np.float64), radius)
    meta = snapshot.index.meta if snapshot.index is not None else {}
    legacy_bmin = snapshot.index.legacy_bmin if snapshot.index is not None else None
    legacy_bmax = snapshot.index.legacy_bmax if snapshot.index is not None else None
    raw = _native.spin_profile(
        sample,
        halo,
        redshift=header.redshift,
        omega_m=header.omega_m,
        box=header.box_mpc_h,
        rmax=rmax,
        nbins=nbins,
        particle_mass=particle_mass,
        legacy_order=legacy_order and legacy_bmin is not None,
        index_meta=meta,
        legacy_bmin=legacy_bmin,
        legacy_bmax=legacy_bmax,
    )
    return SpinProfile(radius_comoving=radius, **raw)
