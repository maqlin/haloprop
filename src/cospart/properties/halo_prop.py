"""Dark-matter halo quantities.

Spin, shape, beta, the bound count, and concentration live here. Each
``*_from_sample`` function calls the halo kernel in ``cpp/halo_prop.cpp``.
Each ``compute_*`` function only reads particles and then calls that.
Energy is evaluated only when the quantity needs bound particles.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cospart import _native
from cospart.catalog import Halo
from cospart.params import Params
from cospart.properties.common import particle_choice, particles, require_velocity, search_radius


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


@dataclass
class HaloBeta:
    rvir: float
    n_selected: int
    beta: float

    def write(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(f"{self.beta}\n")


@dataclass
class UnboundCount:
    rvir: float
    n_selected: int
    n_bound: int
    n_unbound: int

    def write(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(f"{self.n_bound} {self.n_unbound}\n")


@dataclass
class Concentration:
    rvir: float
    n_selected: int
    cvmax: float

    def write(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(f"{self.cvmax}\n")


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

    ``vel`` is required. ``rmax`` is in units of Rvir. ``bound_only`` turns
    on the potential and the bound/unbound split.
    """
    require_velocity(sample, "spin")
    raw = _native.spin_profile(
        sample, halo, redshift=redshift, omega_m=omega_m, box=box,
        rmax=rmax, nbins=nbins, particle_mass=particle_mass, bound_only=bound_only,
    )
    rvir = _native.rvir(redshift, omega_m, halo.mvir * 1.0e10)
    return SpinProfile(radius_comoving=rvir * rmax * (1.0 + redshift), **raw)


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
    """
    choice = particle_choice(params, particles_mode)
    halo_cfg = params.halo if params is not None else None
    radius, rmax_value, redshift, omega_m, box, mass = search_radius(snapshot, halo, params, rmax)
    if particle_mass is not None:
        mass = particle_mass
    nbins_value = halo_cfg.nbins if nbins is None and halo_cfg is not None else (16 if nbins is None else nbins)
    sample = particles(snapshot, halo, radius, velocities=True, allow_full_scan=allow_full_scan)
    return spin_profile_from_sample(
        sample, halo, redshift=redshift, omega_m=omega_m, box=box,
        rmax=rmax_value, nbins=nbins_value, particle_mass=mass, bound_only=(choice == "bound"),
    )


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

    ``vel`` is required when ``bound_only`` is true.
    """
    if bound_only:
        require_velocity(sample, "shape")
    raw = _native.shape(
        sample, halo, redshift=redshift, omega_m=omega_m, box=box, rmax=rmax,
        particle_mass=particle_mass, shape_radius=shape_radius,
        shape_iterations=shape_iterations, bound_only=bound_only,
    )
    return HaloShape(mvir=float(halo.mvir), **raw)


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
    """Axis lengths and axes inside ``shape_radius * Rvir``."""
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
    return shape_from_sample(
        sample, halo, redshift=redshift, omega_m=omega_m, box=box, rmax=rmax_value,
        particle_mass=mass, shape_radius=shape_r, shape_iterations=shape_n,
        bound_only=(choice == "bound"),
    )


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
    """Velocity anisotropy of the particles already stored in ``sample``."""
    require_velocity(sample, "beta")
    raw = _native.beta(
        sample, halo, redshift=redshift, omega_m=omega_m, box=box, rmax=rmax,
        particle_mass=particle_mass, bound_only=bound_only,
    )
    return HaloBeta(**raw)


def compute_beta(
    snapshot,
    halo: Halo,
    params: Params | None = None,
    rmax: float | None = None,
    particle_mass: float | None = None,
    particles_mode: str | None = None,
    allow_full_scan: bool = False,
) -> HaloBeta:
    """``beta = 1 - (sigma_theta^2 + sigma_phi^2) / (2 sigma_r^2)`` inside Rvir."""
    choice = particle_choice(params, particles_mode)
    radius, rmax_value, redshift, omega_m, box, mass = search_radius(snapshot, halo, params, rmax)
    if particle_mass is not None:
        mass = particle_mass
    sample = particles(snapshot, halo, radius, velocities=True, allow_full_scan=allow_full_scan)
    return beta_from_sample(
        sample, halo, redshift=redshift, omega_m=omega_m, box=box, rmax=rmax_value,
        particle_mass=mass, bound_only=(choice == "bound"),
    )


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
    """Bound and unbound counts for the particles already stored in ``sample``."""
    require_velocity(sample, "unbound")
    raw = _native.unbound(
        sample, halo, redshift=redshift, omega_m=omega_m, box=box, rmax=rmax,
        particle_mass=particle_mass,
    )
    return UnboundCount(**raw)


def compute_unbound(
    snapshot,
    halo: Halo,
    params: Params | None = None,
    rmax: float | None = None,
    particle_mass: float | None = None,
    particles_mode: str | None = None,
    allow_full_scan: bool = False,
) -> UnboundCount:
    choice = particle_choice(params, particles_mode)
    if choice != "bound":
        raise ValueError("compute_unbound counts the energy split, so halo.particles must be 'bound'")
    radius, rmax_value, redshift, omega_m, box, mass = search_radius(snapshot, halo, params, rmax)
    if particle_mass is not None:
        mass = particle_mass
    sample = particles(snapshot, halo, radius, velocities=True, allow_full_scan=allow_full_scan)
    return unbound_from_sample(
        sample, halo, redshift=redshift, omega_m=omega_m, box=box, rmax=rmax_value,
        particle_mass=mass,
    )


def concentration_from_sample(
    sample: dict,
    halo: Halo,
    *,
    redshift: float,
    omega_m: float,
    box: float,
    particle_mass: float = 4.7e7,
    bound_only: bool = False,
) -> Concentration:
    """``c_vmax`` from particles already stored in ``sample``.

    ``bound_only`` evaluates the potential and keeps particles with
    ``pe > ke``. That path requires ``sample["vel"]``. ``bound_only`` false
    uses every particle inside Rvir and does not read velocities.
    """
    if bound_only:
        require_velocity(sample, "concentration")
    raw = _native.concentration(
        sample["pos"], halo, redshift=redshift, omega_m=omega_m, box=box,
        particle_mass=particle_mass, vel=sample.get("vel"), bound_only=bound_only,
    )
    return Concentration(**raw)


def compute_concentration(
    snapshot,
    halo: Halo,
    params: Params | None = None,
    particle_mass: float | None = None,
    particles_mode: str | None = None,
    allow_full_scan: bool = False,
) -> Concentration:
    choice = particle_choice(params, particles_mode)
    radius, _rmax, redshift, omega_m, box, mass = search_radius(snapshot, halo, params, rmax=1.0)
    if particle_mass is not None:
        mass = particle_mass
    sample = particles(
        snapshot, halo, radius, velocities=(choice == "bound"), allow_full_scan=allow_full_scan,
    )
    return concentration_from_sample(
        sample, halo, redshift=redshift, omega_m=omega_m, box=box, particle_mass=mass,
        bound_only=(choice == "bound"),
    )
