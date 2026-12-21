"""ctypes binding for libcospart.so."""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np

_LIB = None


class _HaloSpinResult(ctypes.Structure):
    _fields_ = [
        ("rvir", ctypes.c_double),
        ("redshift", ctypes.c_double),
        ("omega0", ctypes.c_double),
        ("nbins", ctypes.c_int32),
        ("n_selected", ctypes.c_int64),
        ("n_bound", ctypes.c_int64),
        ("n_unbound", ctypes.c_int64),
    ]


class _HaloScalars(ctypes.Structure):
    _fields_ = [
        ("cvmax", ctypes.c_double),
        ("beta", ctypes.c_double),
        ("alen", ctypes.c_double),
        ("blen", ctypes.c_double),
        ("clen", ctypes.c_double),
        ("a_axis", ctypes.c_double * 3),
        ("b_axis", ctypes.c_double * 3),
        ("c_axis", ctypes.c_double * 3),
    ]


def _spin_argtypes():
    return [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int64,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.POINTER(_HaloSpinResult),
    ]


def _library_path() -> Path:
    folder = Path(__file__).resolve().parent
    exact = folder / "libcospart.so"
    if exact.is_file():
        return exact
    matches = sorted(folder.glob("libcospart*.so"))
    if matches:
        return matches[0]
    raise FileNotFoundError(
        f"missing {exact}; build it with `pip install .` from the repository "
        "(needs g++ with OpenMP and make), or run `make` in the repository root"
    )


def load_library():
    global _LIB
    if _LIB is not None:
        return _LIB
    path = _library_path()
    lib = ctypes.CDLL(str(path))
    lib.haloprop_rvir.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double]
    lib.haloprop_rvir.restype = ctypes.c_double
    lib.haloprop_hubble_scaling.argtypes = [ctypes.c_double, ctypes.c_double]
    lib.haloprop_hubble_scaling.restype = ctypes.c_double
    lib.haloprop_spin_profile.argtypes = _spin_argtypes()
    lib.haloprop_spin_profile.restype = ctypes.c_int
    energy = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int64,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_float,
        ctypes.c_float,
    ]
    lib.haloprop_shape.argtypes = energy + [
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(_HaloScalars),
        ctypes.POINTER(_HaloSpinResult),
    ]
    lib.haloprop_shape.restype = ctypes.c_int
    lib.haloprop_beta.argtypes = energy + [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(_HaloSpinResult),
    ]
    lib.haloprop_beta.restype = ctypes.c_int
    lib.haloprop_unbound.argtypes = energy + [ctypes.POINTER(_HaloSpinResult)]
    lib.haloprop_unbound.restype = ctypes.c_int
    lib.haloprop_concentration.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int64,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(_HaloSpinResult),
    ]
    lib.haloprop_concentration.restype = ctypes.c_int
    lib.haloprop_environment.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int64,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.haloprop_environment.restype = ctypes.c_int
    _LIB = lib
    return lib


def rvir(redshift: float, omega_m: float, mvir_msun_h: float) -> float:
    return float(load_library().haloprop_rvir(redshift, omega_m, mvir_msun_h))


def hubble_scaling(redshift: float, omega_m: float) -> float:
    return float(load_library().haloprop_hubble_scaling(redshift, omega_m))


def spin_profile(sample: dict, halo, *, redshift: float, omega_m: float, box: float,
                 rmax: float = 4.0, nbins: int = 16, particle_mass: float = 4.7e7,
                 bound_only: bool = True) -> dict:
    lib = load_library()
    pos = np.ascontiguousarray(sample["pos"], dtype=np.float32)
    vel = np.ascontiguousarray(sample["vel"], dtype=np.float32)
    n = pos.shape[0]
    out_n = np.zeros(2 * nbins, np.float32)
    out_spin = np.zeros((2, nbins, 3), np.float32)
    out_vel = np.zeros((2, nbins, 3), np.float32)
    text = ctypes.create_string_buffer(nbins * 2 * 256)
    result = _HaloSpinResult()
    rc = lib.haloprop_spin_profile(
        pos.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        vel.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        n,
        float(halo.x), float(halo.y), float(halo.z),
        float(halo.vx), float(halo.vy), float(halo.vz),
        float(halo.mvir),
        float(redshift), float(omega_m), float(box),
        float(rmax), int(nbins), float(particle_mass),
        1 if bound_only else 0,
        out_n.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_spin.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_vel.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        text, len(text),
        ctypes.byref(result),
    )
    if rc != 0:
        raise RuntimeError(f"haloprop_spin_profile failed with code {rc}")
    return {
        "n": out_n.reshape(2, nbins),
        "spin": out_spin,
        "vel": out_vel,
        "text": text.value.decode(),
        "rvir": result.rvir,
        "n_selected": int(result.n_selected),
        "n_bound": int(result.n_bound),
        "n_unbound": int(result.n_unbound),
    }


def _energy_call(sample, halo, *, redshift, omega_m, box, rmax, particle_mass):
    pos = np.ascontiguousarray(sample["pos"], dtype=np.float32)
    if "vel" in sample and sample["vel"] is not None:
        vel = np.ascontiguousarray(sample["vel"], dtype=np.float32)
        vel_ptr = vel.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    else:
        vel = None
        vel_ptr = None
    n = pos.shape[0]
    args = (
        pos.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        vel_ptr,
        n,
        float(halo.x), float(halo.y), float(halo.z),
        float(halo.vx), float(halo.vy), float(halo.vz),
        float(halo.mvir),
        float(redshift), float(omega_m), float(box),
        float(rmax), float(particle_mass),
    )
    keep = (pos, vel)
    return args, keep


def shape(sample: dict, halo, *, redshift: float, omega_m: float, box: float,
          rmax: float = 4.0, particle_mass: float = 4.7e7,
          shape_radius: float = 1.0, shape_iterations: int = 50,
          bound_only: bool = True) -> dict:
    lib = load_library()
    args, keep = _energy_call(
        sample, halo, redshift=redshift, omega_m=omega_m, box=box, rmax=rmax,
        particle_mass=particle_mass,
    )
    scalars = _HaloScalars()
    meta = _HaloSpinResult()
    rc = lib.haloprop_shape(
        *args, float(shape_radius), int(shape_iterations), 1 if bound_only else 0,
        ctypes.byref(scalars), ctypes.byref(meta),
    )
    del keep
    if rc != 0:
        raise RuntimeError(f"haloprop_shape failed with code {rc}")
    return {
        "rvir": meta.rvir,
        "n_selected": int(meta.n_selected),
        "alen": float(scalars.alen),
        "blen": float(scalars.blen),
        "clen": float(scalars.clen),
        "a_axis": np.array(list(scalars.a_axis), dtype=np.float64),
        "b_axis": np.array(list(scalars.b_axis), dtype=np.float64),
        "c_axis": np.array(list(scalars.c_axis), dtype=np.float64),
    }


def beta(sample: dict, halo, *, redshift: float, omega_m: float, box: float,
         rmax: float = 4.0, particle_mass: float = 4.7e7,
         bound_only: bool = True) -> dict:
    lib = load_library()
    args, keep = _energy_call(
        sample, halo, redshift=redshift, omega_m=omega_m, box=box, rmax=rmax,
        particle_mass=particle_mass,
    )
    value = ctypes.c_double()
    meta = _HaloSpinResult()
    rc = lib.haloprop_beta(*args, 1 if bound_only else 0, ctypes.byref(value), ctypes.byref(meta))
    del keep
    if rc != 0:
        raise RuntimeError(f"haloprop_beta failed with code {rc}")
    return {"rvir": meta.rvir, "n_selected": int(meta.n_selected), "beta": float(value.value)}


def unbound(sample: dict, halo, *, redshift: float, omega_m: float, box: float,
            rmax: float = 4.0, particle_mass: float = 4.7e7) -> dict:
    lib = load_library()
    args, keep = _energy_call(
        sample, halo, redshift=redshift, omega_m=omega_m, box=box, rmax=rmax,
        particle_mass=particle_mass,
    )
    meta = _HaloSpinResult()
    rc = lib.haloprop_unbound(*args, ctypes.byref(meta))
    del keep
    if rc != 0:
        raise RuntimeError(f"haloprop_unbound failed with code {rc}")
    return {
        "rvir": meta.rvir,
        "n_selected": int(meta.n_selected),
        "n_bound": int(meta.n_bound),
        "n_unbound": int(meta.n_unbound),
    }


def concentration(pos: np.ndarray, halo, *, redshift: float, omega_m: float, box: float,
                  particle_mass: float = 4.7e7, vel: np.ndarray | None = None,
                  bound_only: bool = False) -> dict:
    lib = load_library()
    coordinates = np.ascontiguousarray(pos, dtype=np.float32)
    if bound_only:
        if vel is None:
            raise ValueError("concentration requires velocities when bound_only is true")
        velocities = np.ascontiguousarray(vel, dtype=np.float32)
        vel_ptr = velocities.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    else:
        velocities = None
        vel_ptr = None
    value = ctypes.c_double()
    meta = _HaloSpinResult()
    rc = lib.haloprop_concentration(
        coordinates.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        vel_ptr,
        coordinates.shape[0],
        float(halo.x), float(halo.y), float(halo.z),
        float(halo.vx), float(halo.vy), float(halo.vz),
        float(halo.mvir),
        float(redshift), float(omega_m), float(box),
        float(particle_mass),
        1 if bound_only else 0,
        ctypes.byref(value),
        ctypes.byref(meta),
    )
    del velocities
    if rc != 0:
        raise RuntimeError(f"haloprop_concentration failed with code {rc}")
    return {"rvir": meta.rvir, "n_selected": int(meta.n_selected), "cvmax": float(value.value)}


def environment(pos: np.ndarray, halo, *, box: float, rmin: float, rmax: float, nbins: int,
                n_particles: int, redshift: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    lib = load_library()
    coordinates = np.ascontiguousarray(pos, dtype=np.float32)
    count = np.zeros(nbins, np.float64)
    delta = np.zeros(nbins, np.float64)
    rc = lib.haloprop_environment(
        coordinates.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        coordinates.shape[0],
        float(halo.x), float(halo.y), float(halo.z),
        float(box), float(redshift), float(rmin), float(rmax), int(nbins), float(n_particles),
        count.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        delta.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    if rc != 0:
        raise RuntimeError(f"haloprop_environment failed with code {rc}")
    return count, delta
