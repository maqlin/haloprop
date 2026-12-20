"""Large-scale shells around a halo.

Pair counts and overdensity are separate calls. Neither builds a tree.
Pair counts follow ``cope_TNG_2pcf.cpp``: logarithmic bins in comoving
Mpc/h, with no division by ``(1 + z)``. Overdensity is

``delta = N / (n_bar * V_shell) - 1``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from haloprop import _native
from haloprop.catalog import Halo
from haloprop.params import Params
from haloprop.properties.common import cosmology, particles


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


def _shells(snapshot, halo, params, rmin, rmax, nbins, allow_full_scan):
    env = params.environment if params is not None else None
    if env is not None and rmin is None and rmax is None and env.binning != "log":
        raise ValueError("environment.binning must be 'log'; that is the cope_TNG_2pcf binning")
    rmin_value = env.rmin_mpc_h if rmin is None and env is not None else (5.0 if rmin is None else rmin)
    rmax_value = env.rmax_mpc_h if rmax is None and env is not None else (12.0 if rmax is None else rmax)
    nbins_value = env.nbins if nbins is None and env is not None else (10 if nbins is None else nbins)
    _redshift, _omega_m, box, _mass = cosmology(snapshot, params)
    sample = particles(snapshot, halo, rmax_value, velocities=False, allow_full_scan=allow_full_scan)
    count, delta = _native.environment(
        sample["pos"], halo, box=box, rmin=rmin_value, rmax=rmax_value,
        nbins=nbins_value, n_particles=snapshot.header.n_particles,
    )
    edges = shell_edges(rmin_value, rmax_value, nbins_value)
    return count, delta, rmin_value, rmax_value, edges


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
    count, _delta, rmin_value, rmax_value, edges = _shells(
        snapshot, halo, params, rmin, rmax, nbins, allow_full_scan,
    )
    return PairCounts(count=count, rmin_mpc_h=rmin_value, rmax_mpc_h=rmax_value, edges_mpc_h=edges)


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
    _count, delta, rmin_value, rmax_value, edges = _shells(
        snapshot, halo, params, rmin, rmax, nbins, allow_full_scan,
    )
    return Overdensity(delta=delta, rmin_mpc_h=rmin_value, rmax_mpc_h=rmax_value, edges_mpc_h=edges)
