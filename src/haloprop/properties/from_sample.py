"""Halo properties from an already-loaded particle sample.

``sample`` is the dict yielded by ``iter_covered_halos`` or returned by
``query_sphere``: ``pos`` is float32 ``(N, 3)``, with optional ``vel``,
``file_id``, and ``row``. Cosmology is an argument. These functions use
that sample as given and call ``haloprop._native`` only.

``compute_spin_profile`` and the other single-halo functions are unchanged.
Each of those still reads the snapshot itself.

Example::

    for halo, sample, status in iter_covered_halos(snapshot, halos, radius):
        profile = spin_profile_from_sample(
            sample, halo, redshift=redshift, omega_m=omega_m, box=box,
        )
"""

from __future__ import annotations

from collections.abc import Iterable

from haloprop import _native
from haloprop.catalog import Halo
from haloprop.properties.beta import HaloBeta
from haloprop.properties.concentration import Concentration
from haloprop.properties.environment import Overdensity, PairCounts, shell_edges
from haloprop.properties.shape import HaloShape
from haloprop.properties.spin import SpinProfile
from haloprop.properties.unbound import UnboundCount

_PROPERTY_NAMES = (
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


def _has_velocity(sample: dict) -> bool:
    return sample.get("vel") is not None


def _require_velocity(sample: dict, quantity: str) -> None:
    if not _has_velocity(sample):
        raise ValueError(f"{quantity} requires sample['vel']")


def _needs_velocity(name: str, bound_only: bool) -> bool:
    if name in _VELOCITY_REQUIRED:
        return True
    return name == "shape" and bound_only


def _velocity_error(names: list[str]) -> ValueError:
    label = ", ".join(names)
    verb = "requires" if len(names) == 1 else "require"
    return ValueError(f"{label} {verb} sample['vel']")


def _radius_comoving(halo: Halo, redshift: float, omega_m: float, rmax: float) -> float:
    """Comoving search radius used by ``compute_spin_profile``: ``Rvir * rmax * (1 + z)``."""
    rvir = _native.rvir(redshift, omega_m, halo.mvir * 1.0e10)
    return rvir * rmax * (1.0 + redshift)


def _environment_arrays(sample: dict, halo: Halo, *, box: float, rmin: float, rmax: float,
                        nbins: int, n_particles: int):
    rmin_value = float(rmin)
    rmax_value = float(rmax)
    nbins_value = int(nbins)
    count, delta = _native.environment(
        sample["pos"],
        halo,
        box=box,
        rmin=rmin_value,
        rmax=rmax_value,
        nbins=nbins_value,
        n_particles=int(n_particles),
    )
    edges = shell_edges(rmin_value, rmax_value, nbins_value)
    return count, delta, rmin_value, rmax_value, edges


def spin_profile_from_sample(
    sample: dict,
    halo: Halo,
    *,
    redshift: float,
    omega_m: float,
    box: float,
    rmax: float = 4.0,
    nbins: int = 16,
    particle_mass: float = 4.7e7,
    bound_only: bool = True,
) -> SpinProfile:
    """Spin profile of the particles already stored in ``sample``.

    ``vel`` is required. ``rmax`` is in units of Rvir. ``radius_comoving``
    is ``Rvir * rmax * (1 + redshift)``, the same comoving radius
    ``compute_spin_profile`` records. The returned object is a ``SpinProfile``.
    """
    _require_velocity(sample, "spin")
    raw = _native.spin_profile(
        sample,
        halo,
        redshift=redshift,
        omega_m=omega_m,
        box=box,
        rmax=rmax,
        nbins=nbins,
        particle_mass=particle_mass,
        bound_only=bound_only,
    )
    radius = _radius_comoving(halo, redshift, omega_m, rmax)
    return SpinProfile(radius_comoving=radius, **raw)


def shape_from_sample(
    sample: dict,
    halo: Halo,
    *,
    redshift: float,
    omega_m: float,
    box: float,
    rmax: float = 4.0,
    particle_mass: float = 4.7e7,
    shape_radius: float = 1.0,
    shape_iterations: int = 50,
    bound_only: bool = True,
) -> HaloShape:
    """Axis ratios of the particles already stored in ``sample``.

    ``vel`` is required when ``bound_only`` is true, because that path
    drops particles with ``pe < ke``. ``mvir`` is copied from ``halo``,
    as in ``compute_shape``. The returned object is a ``HaloShape``.
    """
    if bound_only:
        _require_velocity(sample, "shape")
    raw = _native.shape(
        sample,
        halo,
        redshift=redshift,
        omega_m=omega_m,
        box=box,
        rmax=rmax,
        particle_mass=particle_mass,
        shape_radius=shape_radius,
        shape_iterations=shape_iterations,
        bound_only=bound_only,
    )
    return HaloShape(mvir=float(halo.mvir), **raw)


def beta_from_sample(
    sample: dict,
    halo: Halo,
    *,
    redshift: float,
    omega_m: float,
    box: float,
    rmax: float = 4.0,
    particle_mass: float = 4.7e7,
    bound_only: bool = True,
) -> HaloBeta:
    """Velocity anisotropy of the particles already stored in ``sample``.

    ``vel`` is required. ``rmax`` is in units of Rvir. The returned object
    is a ``HaloBeta``.
    """
    _require_velocity(sample, "beta")
    raw = _native.beta(
        sample,
        halo,
        redshift=redshift,
        omega_m=omega_m,
        box=box,
        rmax=rmax,
        particle_mass=particle_mass,
        bound_only=bound_only,
    )
    return HaloBeta(**raw)


def unbound_from_sample(
    sample: dict,
    halo: Halo,
    *,
    redshift: float,
    omega_m: float,
    box: float,
    rmax: float = 4.0,
    particle_mass: float = 4.7e7,
) -> UnboundCount:
    """Bound and unbound counts for the particles already stored in ``sample``.

    ``vel`` is required. The native unbound kernel always evaluates the
    potential; it has no ``bound_only`` flag. ``rmax`` is in units of Rvir.
    The returned object is an ``UnboundCount``.
    """
    _require_velocity(sample, "unbound")
    raw = _native.unbound(
        sample,
        halo,
        redshift=redshift,
        omega_m=omega_m,
        box=box,
        rmax=rmax,
        particle_mass=particle_mass,
    )
    return UnboundCount(**raw)


def concentration_from_sample(
    sample: dict,
    halo: Halo,
    *,
    redshift: float,
    omega_m: float,
    box: float,
    particle_mass: float = 4.7e7,
) -> Concentration:
    """``c_vmax`` from positions already stored in ``sample``.

    Only ``sample["pos"]`` is passed to the kernel. Particles with
    ``r / Rvir >= 1`` are dropped there, so a sample gathered out to
    4 Rvir is valid. The returned object is a ``Concentration``.
    """
    raw = _native.concentration(
        sample["pos"],
        halo,
        redshift=redshift,
        omega_m=omega_m,
        box=box,
        particle_mass=particle_mass,
    )
    return Concentration(**raw)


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

    ``rmin`` and ``rmax`` are comoving Mpc/h, the same binning as
    ``compute_pair_counts``. ``n_particles`` is the total dark-matter
    count in the box and is supplied by the caller. The returned object
    is a ``PairCounts``.
    """
    count, _delta, rmin_value, rmax_value, edges = _environment_arrays(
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

    ``rmin`` and ``rmax`` are comoving Mpc/h. ``n_particles`` is the total
    dark-matter count in the box and is supplied by the caller.
    ``delta = N / (n_bar * V_shell) - 1``. The returned object is an ``Overdensity``.
    """
    _count, delta, rmin_value, rmax_value, edges = _environment_arrays(
        sample, halo, box=box, rmin=rmin, rmax=rmax, nbins=nbins, n_particles=n_particles,
    )
    return Overdensity(
        delta=delta, rmin_mpc_h=rmin_value, rmax_mpc_h=rmax_value, edges_mpc_h=edges,
    )


def _property_names(which: Iterable[str] | None) -> tuple[str, ...]:
    if which is None:
        raise ValueError(
            "which is required; pass the property names to compute, "
            "for example {'spin', 'concentration'}"
        )
    if isinstance(which, (str, bytes)):
        raise TypeError("which must be a collection of property names, not a string")
    names = tuple(dict.fromkeys(which))
    unknown = [name for name in names if name not in _PROPERTY_NAMES]
    if unknown:
        listed = ", ".join(repr(name) for name in unknown)
        raise ValueError(f"unknown property {listed}")
    return names


def _require_requested_velocities(sample: dict, names: tuple[str, ...], bound_only: bool) -> None:
    needed = [name for name in names if _needs_velocity(name, bound_only)]
    if needed and not _has_velocity(sample):
        raise _velocity_error(needed)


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
) -> dict:
    """Compute the named properties of one already-loaded sample.

    ``which`` is required. Names are ``spin``, ``shape``, ``beta``,
    ``unbound``, ``concentration``, ``pair_counts``, and ``overdensity``.
    Only those names are computed. The result is a dict of the same
    dataclasses the ``compute_*`` functions return.

    ``rmax`` is in units of Rvir and applies to spin, shape, beta, and
    unbound. ``nbins`` is the spin-profile bin count. ``shell_rmin`` and
    ``shell_rmax`` are comoving Mpc/h for pair counts and overdensity,
    together with ``shell_nbins`` and ``n_particles``.

    If a requested quantity needs velocities and ``sample["vel"]`` is
    missing, this raises ``ValueError`` naming that quantity and does not
    compute the others.
    """
    names = _property_names(which)
    _require_requested_velocities(sample, names, bound_only)
    _require_shell_arguments(names, shell_rmin, shell_rmax, shell_nbins, n_particles)
    out: dict = {}
    shells = None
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
                particle_mass=particle_mass,
            )
        elif name in _SHELL_NAMES:
            if shells is None:
                shells = _environment_arrays(
                    sample, halo, box=box, rmin=shell_rmin, rmax=shell_rmax,
                    nbins=shell_nbins, n_particles=n_particles,
                )
            count, delta, rmin_value, rmax_value, edges = shells
            if name == "pair_counts":
                out[name] = PairCounts(
                    count=count, rmin_mpc_h=rmin_value, rmax_mpc_h=rmax_value, edges_mpc_h=edges.copy(),
                )
            else:
                out[name] = Overdensity(
                    delta=delta, rmin_mpc_h=rmin_value, rmax_mpc_h=rmax_value, edges_mpc_h=edges.copy(),
                )
    return out
