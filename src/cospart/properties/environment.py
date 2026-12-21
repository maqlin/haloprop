"""Large-scale shells around a halo.

Pair counts and overdensity are separate calls. Neither builds a tree.
Pair counts follow ``cope_TNG_2pcf.cpp``: logarithmic bins in comoving
Mpc/h, with no division by ``(1 + z)``. Overdensity is

``delta = N / (n_bar * V_shell) - 1``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cospart import _native
from cospart.catalog import Halo
from cospart.params import Params
from cospart.properties.common import cosmology, particles


@dataclass
class PairCounts:
    count: np.ndarray
    rmin_mpc_h: float
    rmax_mpc_h: float
    edges_mpc_h: np.ndarray

    def write(self, path: str) -> None:
        fields = []
        for value in self.count:
            number = float(value)
            fields.append(str(int(number)) if number.is_integer() else str(number))
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(" ".join(fields) + " \n")


@dataclass
class Overdensity:
    delta: np.ndarray
    rmin_mpc_h: float
    rmax_mpc_h: float
    edges_mpc_h: np.ndarray

    def write(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(" ".join(str(value) for value in self.delta) + " \n")


def shell_edges(rmin: float, rmax: float, nbins: int) -> np.ndarray:
    return rmin * (rmax / rmin) ** (np.arange(nbins + 1, dtype=np.float64) / nbins)


def _shell_settings(params, rmin, rmax, nbins):
    env = params.environment if params is not None else None
    if env is not None and rmin is None and rmax is None and env.binning != "log":
        raise ValueError("environment.binning must be 'log'; that is the cope_TNG_2pcf binning")
    rmin_value = env.rmin_mpc_h if rmin is None and env is not None else (5.0 if rmin is None else rmin)
    rmax_value = env.rmax_mpc_h if rmax is None and env is not None else (12.0 if rmax is None else rmax)
    nbins_value = env.nbins if nbins is None and env is not None else (10 if nbins is None else nbins)
    return float(rmin_value), float(rmax_value), int(nbins_value)


def shells_from_sample(
    sample: dict,
    halo: Halo,
    *,
    box: float,
    rmin: float,
    rmax: float,
    nbins: int,
    n_particles: int,
):
    """Shell counts and overdensity for particles already stored in ``sample``."""
    count, delta = _native.environment(
        sample["pos"],
        halo,
        box=box,
        rmin=float(rmin),
        rmax=float(rmax),
        nbins=int(nbins),
        n_particles=int(n_particles),
    )
    edges = shell_edges(float(rmin), float(rmax), int(nbins))
    return count, delta, float(rmin), float(rmax), edges


def pair_counts_from_sample(
    sample: dict,
    halo: Halo,
    *,
    box: float,
    rmin: float,
    rmax: float,
    nbins: int,
    n_particles: int,
) -> PairCounts:
    """Particles per logarithmic comoving shell, from ``sample["pos"]``.

    ``rmin`` and ``rmax`` are comoving Mpc/h. ``n_particles`` is the total
    dark-matter count in the box and is supplied by the caller.
    """
    count, _delta, rmin_value, rmax_value, edges = shells_from_sample(
        sample, halo, box=box, rmin=rmin, rmax=rmax, nbins=nbins, n_particles=n_particles,
    )
    return PairCounts(
        count=count, rmin_mpc_h=rmin_value, rmax_mpc_h=rmax_value, edges_mpc_h=edges,
    )


def overdensity_from_sample(
    sample: dict,
    halo: Halo,
    *,
    box: float,
    rmin: float,
    rmax: float,
    nbins: int,
    n_particles: int,
) -> Overdensity:
    """Overdensity of logarithmic comoving shells, from ``sample["pos"]``.

    ``delta = N / (n_bar * V_shell) - 1``. ``n_particles`` is the total
    dark-matter count in the box.
    """
    _count, delta, rmin_value, rmax_value, edges = shells_from_sample(
        sample, halo, box=box, rmin=rmin, rmax=rmax, nbins=nbins, n_particles=n_particles,
    )
    return Overdensity(
        delta=delta, rmin_mpc_h=rmin_value, rmax_mpc_h=rmax_value, edges_mpc_h=edges,
    )


def _read_shells(snapshot, halo, params, rmin, rmax, nbins, allow_full_scan):
    rmin_value, rmax_value, nbins_value = _shell_settings(params, rmin, rmax, nbins)
    _redshift, _omega_m, box, _mass = cosmology(snapshot, params)
    sample = particles(snapshot, halo, rmax_value, velocities=False, allow_full_scan=allow_full_scan)
    return sample, box, rmin_value, rmax_value, nbins_value, snapshot.header.n_particles


def compute_pair_counts(
    snapshot,
    halo: Halo,
    params: Params | None = None,
    rmin: float | None = None,
    rmax: float | None = None,
    nbins: int | None = None,
    allow_full_scan: bool = False,
) -> PairCounts:
    """Particles per logarithmic comoving shell. This is the two-point count."""
    sample, box, rmin_value, rmax_value, nbins_value, n_particles = _read_shells(
        snapshot, halo, params, rmin, rmax, nbins, allow_full_scan,
    )
    return pair_counts_from_sample(
        sample, halo, box=box, rmin=rmin_value, rmax=rmax_value,
        nbins=nbins_value, n_particles=n_particles,
    )


def compute_overdensity(
    snapshot,
    halo: Halo,
    params: Params | None = None,
    rmin: float | None = None,
    rmax: float | None = None,
    nbins: int | None = None,
    allow_full_scan: bool = False,
) -> Overdensity:
    """Overdensity of the same logarithmic shells. No halo-internal properties."""
    sample, box, rmin_value, rmax_value, nbins_value, n_particles = _read_shells(
        snapshot, halo, params, rmin, rmax, nbins, allow_full_scan,
    )
    return overdensity_from_sample(
        sample, halo, box=box, rmin=rmin_value, rmax=rmax_value,
        nbins=nbins_value, n_particles=n_particles,
    )
