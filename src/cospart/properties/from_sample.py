"""Run already-loaded samples through one or more property functions.

Each quantity lives in its own module. This file only checks that the
request is complete, then calls those functions. It does not read a
snapshot and it does not call the kernel itself.

``sample`` is the dict yielded by ``iter_covered_halos`` or returned by
``query_sphere``: ``pos`` is float32 ``(N, 3)``, with optional ``vel``,
``file_id``, and ``row``.
"""

from __future__ import annotations

from collections.abc import Iterable

from cospart.catalog import Halo
from cospart.properties.environment import overdensity_from_sample, pair_counts_from_sample
from cospart.properties.halo_prop import (
    beta_from_sample,
    concentration_from_sample,
    shape_from_sample,
    spin_profile_from_sample,
    unbound_from_sample,
)

__all__ = [
    "beta_from_sample",
    "concentration_from_sample",
    "overdensity_from_sample",
    "pair_counts_from_sample",
    "properties_from_sample",
    "shape_from_sample",
    "spin_profile_from_sample",
    "unbound_from_sample",
]

_NAMES = (
    "spin",
    "shape",
    "beta",
    "unbound",
    "concentration",
    "pair_counts",
    "overdensity",
)
_VELOCITY_REQUIRED = frozenset({"spin", "beta", "unbound"})
_SHELL_NAMES = frozenset({"pair_counts", "overdensity"})


def _needs_velocity(name: str, bound_only: bool) -> bool:
    if name in _VELOCITY_REQUIRED:
        return True
    return name in ("shape", "concentration") and bound_only


def _property_names(which: Iterable[str] | None) -> tuple[str, ...]:
    if which is None:
        raise ValueError(
            "which is required; pass the property names to compute, "
            "for example {'spin', 'concentration'}"
        )
    if isinstance(which, (str, bytes)):
        raise TypeError("which must be a collection of property names, not a string")
    names = tuple(dict.fromkeys(which))
    unknown = [name for name in names if name not in _NAMES]
    if unknown:
        listed = ", ".join(repr(name) for name in unknown)
        raise ValueError(f"unknown property {listed}")
    return names


def _require_requested_velocities(sample: dict, names: tuple[str, ...], bound_only: bool) -> None:
    needed = [name for name in names if _needs_velocity(name, bound_only)]
    if needed and sample.get("vel") is None:
        label = ", ".join(needed)
        verb = "requires" if len(needed) == 1 else "require"
        raise ValueError(f"{label} {verb} sample['vel']")


def _require_shell_arguments(names: tuple[str, ...], shell_rmin, shell_rmax, shell_nbins, n_particles) -> None:
    needed = [name for name in names if name in _SHELL_NAMES]
    if not needed:
        return
    missing = []
    if shell_rmin is None:
        missing.append("shell_rmin")
    if shell_rmax is None:
        missing.append("shell_rmax")
    if shell_nbins is None:
        missing.append("shell_nbins")
    if n_particles is None:
        missing.append("n_particles")
    if missing:
        label = ", ".join(needed)
        verb = "requires" if len(needed) == 1 else "require"
        raise ValueError(f"{label} {verb} {', '.join(missing)}")


def properties_from_sample(
    sample: dict,
    halo: Halo,
    *,
    redshift: float,
    omega_m: float,
    box: float,
    which: Iterable[str],
    rmax: float = 4.0,
    nbins: int = 16,
    particle_mass: float = 4.7e7,
    bound_only: bool = True,
    shape_radius: float = 1.0,
    shape_iterations: int = 50,
    shell_rmin: float | None = None,
    shell_rmax: float | None = None,
    shell_nbins: int | None = None,
    n_particles: int | None = None,
    units: str = "physical",
) -> dict:
    """Compute the named properties of one already-loaded sample.

    ``which`` is required. Names are ``spin``, ``shape``, ``beta``,
    ``unbound``, ``concentration``, ``pair_counts``, and ``overdensity``.
    Only those names are computed. The result is a dict of the same
    dataclasses the ``compute_*`` functions return.

    ``rmax`` is in units of Rvir and applies to spin, shape, beta, and
    unbound. ``nbins`` is the spin-profile bin count. ``shell_rmin`` and
    ``shell_rmax`` are physical Mpc/h for pair counts and overdensity,
    together with ``shell_nbins`` and ``n_particles``.

    If a requested quantity needs velocities and ``sample["vel"]`` is
    missing, this raises ``ValueError`` naming that quantity and does not
    compute the others.
    """
    names = _property_names(which)
    _require_requested_velocities(sample, names, bound_only)
    _require_shell_arguments(names, shell_rmin, shell_rmax, shell_nbins, n_particles)
    out: dict = {}
    for name in names:
        if name == "spin":
            out[name] = spin_profile_from_sample(
                sample, halo, redshift=redshift, omega_m=omega_m, box=box,
                rmax=rmax, nbins=nbins, particle_mass=particle_mass, bound_only=bound_only,
            )
        elif name == "shape":
            out[name] = shape_from_sample(
                sample, halo, redshift=redshift, omega_m=omega_m, box=box,
                rmax=rmax, particle_mass=particle_mass, shape_radius=shape_radius,
                shape_iterations=shape_iterations, bound_only=bound_only,
            )
        elif name == "beta":
            out[name] = beta_from_sample(
                sample, halo, redshift=redshift, omega_m=omega_m, box=box,
                rmax=rmax, particle_mass=particle_mass, bound_only=bound_only,
            )
        elif name == "unbound":
            out[name] = unbound_from_sample(
                sample, halo, redshift=redshift, omega_m=omega_m, box=box,
                rmax=rmax, particle_mass=particle_mass,
            )
        elif name == "concentration":
            out[name] = concentration_from_sample(
                sample, halo, redshift=redshift, omega_m=omega_m, box=box,
                particle_mass=particle_mass, bound_only=bound_only,
            )
        elif name == "pair_counts":
            out[name] = pair_counts_from_sample(
                sample, halo, box=box, rmin=shell_rmin, rmax=shell_rmax,
                nbins=shell_nbins, n_particles=n_particles, redshift=redshift, units=units,
            )
        elif name == "overdensity":
            out[name] = overdensity_from_sample(
                sample, halo, box=box, rmin=shell_rmin, rmax=shell_rmax,
                nbins=shell_nbins, n_particles=n_particles, redshift=redshift, units=units,
            )
    return out
