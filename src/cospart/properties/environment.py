"""Large-scale shells around a halo.

Pair counts and overdensity always use every particle in the shell.
They do not evaluate the potential and they ignore ``halo.particles``.
Shell edges are physical Mpc/h by default (``environment.units`` is
``physical``): a comoving separation is divided by ``(1 + z)``.
``comoving`` leaves that separation unchanged. Overdensity is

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


def shell_units(units: str | None, params: Params | None = None) -> str:
    """``physical`` divides comoving separations by ``1 + z``. ``comoving`` does not."""
    if units is None and params is not None:
        units = params.environment.units
    chosen = "physical" if units is None else str(units)
    if chosen not in ("physical", "comoving"):
        raise ValueError("environment.units must be 'physical' or 'comoving'")
    return chosen


def _shell_settings(params, rmin, rmax, nbins, units):
    env = params.environment if params is not None else None
    if env is not None and rmin is None and rmax is None and env.binning != "log":
        raise ValueError("environment.binning must be 'log'; that is the cope_TNG_2pcf binning")
    rmin_value = env.rmin_mpc_h if rmin is None and env is not None else (5.0 if rmin is None else rmin)
    rmax_value = env.rmax_mpc_h if rmax is None and env is not None else (12.0 if rmax is None else rmax)
    nbins_value = env.nbins if nbins is None and env is not None else (10 if nbins is None else nbins)
    return float(rmin_value), float(rmax_value), int(nbins_value), shell_units(units, params)


def shells_from_sample(
    sample: dict,
    halo: Halo,
    *,
    box: float,
    rmin: float,
    rmax: float,
    nbins: int,
    n_particles: int,
    redshift: float = 0.0,
    units: str = "physical",
):
    """Shell counts and overdensity for particles already stored in ``sample``.

    ``rmin`` and ``rmax`` use ``units``. ``physical`` divides the comoving
    separation by ``1 + z``. ``comoving`` does not. ``box`` is comoving.
    """
    chosen = shell_units(units)
    scale_redshift = float(redshift) if chosen == "physical" else 0.0
    count, delta = _native.environment(
        sample["pos"],
        halo,
        box=box,
        rmin=float(rmin),
        rmax=float(rmax),
        nbins=int(nbins),
        n_particles=int(n_particles),
        redshift=scale_redshift,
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
    redshift: float = 0.0,
    units: str = "physical",
) -> PairCounts:
    """Particles per logarithmic shell, from ``sample["pos"]``.

    ``units`` is ``physical`` (default) or ``comoving``. ``n_particles`` is
    the total dark-matter count in the box.
    """
    count, _delta, rmin_value, rmax_value, edges = shells_from_sample(
        sample, halo, box=box, rmin=rmin, rmax=rmax, nbins=nbins,
        n_particles=n_particles, redshift=redshift, units=units,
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
    redshift: float = 0.0,
    units: str = "physical",
) -> Overdensity:
    """Overdensity of logarithmic shells, from ``sample["pos"]``.

    ``delta = N / (n_bar * V_shell) - 1``. ``units`` selects physical
    (default) or comoving lengths for the shell and the mean density.
    """
    _count, delta, rmin_value, rmax_value, edges = shells_from_sample(
        sample, halo, box=box, rmin=rmin, rmax=rmax, nbins=nbins,
        n_particles=n_particles, redshift=redshift, units=units,
    )
    return Overdensity(
        delta=delta, rmin_mpc_h=rmin_value, rmax_mpc_h=rmax_value, edges_mpc_h=edges,
    )


def _read_shells(snapshot, halo, params, rmin, rmax, nbins, units, allow_full_scan):
    rmin_value, rmax_value, nbins_value, chosen = _shell_settings(params, rmin, rmax, nbins, units)
    redshift, _omega_m, box, _mass = cosmology(snapshot, params)
    reach = rmax_value * (1.0 + redshift) if chosen == "physical" else rmax_value
    sample = particles(snapshot, halo, reach, velocities=False, allow_full_scan=allow_full_scan)
    return sample, box, rmin_value, rmax_value, nbins_value, snapshot.header.n_particles, redshift, chosen


def compute_pair_counts(
    snapshot,
    halo: Halo,
    params: Params | None = None,
    rmin: float | None = None,
    rmax: float | None = None,
    nbins: int | None = None,
    units: str | None = None,
    allow_full_scan: bool = False,
) -> PairCounts:
    """Particles per logarithmic shell. ``units`` is ``physical`` or ``comoving``."""
    sample, box, rmin_value, rmax_value, nbins_value, n_particles, redshift, chosen = _read_shells(
        snapshot, halo, params, rmin, rmax, nbins, units, allow_full_scan,
    )
    return pair_counts_from_sample(
        sample, halo, box=box, rmin=rmin_value, rmax=rmax_value,
        nbins=nbins_value, n_particles=n_particles, redshift=redshift, units=chosen,
    )


def compute_overdensity(
    snapshot,
    halo: Halo,
    params: Params | None = None,
    rmin: float | None = None,
    rmax: float | None = None,
    nbins: int | None = None,
    units: str | None = None,
    allow_full_scan: bool = False,
) -> Overdensity:
    """Overdensity of the same logarithmic shells. No halo-internal properties."""
    sample, box, rmin_value, rmax_value, nbins_value, n_particles, redshift, chosen = _read_shells(
        snapshot, halo, params, rmin, rmax, nbins, units, allow_full_scan,
    )
    return overdensity_from_sample(
        sample, halo, box=box, rmin=rmin_value, rmax=rmax_value,
        nbins=nbins_value, n_particles=n_particles, redshift=redshift, units=chosen,
    )
