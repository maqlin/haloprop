"""Cosmology helpers copied from mqlcosmo_halo.cpp.

Lengths are comoving Mpc/h and masses are Msun/h. The constants are the
same literals as the C++ reference, including pi = 3.141592653.
"""

from __future__ import annotations

import math

PI = 3.141592653
CRITICAL_DENSITY = 2.77519737e11  # h^2 Msun / Mpc^3


def _weff(a: float) -> float:
    wa = 0.0
    w0 = -1.0
    if a != -1.0:
        return w0 + wa - wa * (a - 1.0) / math.log(a)
    return w0


def hubble_scaling(redshift: float, omega_m: float) -> float:
    """E(z) = H(z) / H0."""
    z1 = 1.0 + redshift
    a = 1.0 / z1
    return math.sqrt(omega_m * z1 ** 3 + (1.0 - omega_m) * a ** (-3.0 * (1.0 + _weff(a))))


def virial_density(redshift: float, omega_m: float) -> float:
    a = 1.0 / (1.0 + redshift)
    cons = omega_m * CRITICAL_DENSITY / a ** 3
    hscale = hubble_scaling(redshift, omega_m)
    x = (omega_m / a ** 3) / hscale ** 2 - 1.0
    delta_vir = (18.0 * PI * PI + 82.0 * x - 39.0 * x * x) / (1.0 + x)
    return delta_vir * cons


def rvir_from_mvir(redshift: float, omega_m: float, mvir_msun_h: float) -> float:
    """Bryan & Norman virial radius, comoving Mpc/h at the snapshot redshift."""
    vird = virial_density(redshift, omega_m)
    return (3.0 * mvir_msun_h / (4.0 * PI * vird)) ** (1.0 / 3.0)
