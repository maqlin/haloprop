"""ctypes binding for libhaloprop.so."""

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


def _library_path() -> Path:
    folder = Path(__file__).resolve().parent
    exact = folder / "libhaloprop.so"
    if exact.is_file():
        return exact
    matches = sorted(folder.glob("libhaloprop*.so"))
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
    lib.haloprop_spin_profile.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int64),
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
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.POINTER(_HaloSpinResult),
    ]
    lib.haloprop_spin_profile.restype = ctypes.c_int
    _LIB = lib
    return lib


def rvir(redshift: float, omega_m: float, mvir_msun_h: float) -> float:
    return float(load_library().haloprop_rvir(redshift, omega_m, mvir_msun_h))


def hubble_scaling(redshift: float, omega_m: float) -> float:
    return float(load_library().haloprop_hubble_scaling(redshift, omega_m))


def spin_profile(sample: dict, halo, *, redshift: float, omega_m: float, box: float,
                 rmax: float = 4.0, nbins: int = 16, particle_mass: float = 4.7e7,
                 legacy_order: bool = True, index_meta: dict | None = None,
                 legacy_bmin: np.ndarray | None = None, legacy_bmax: np.ndarray | None = None) -> dict:
    lib = load_library()
    pos = np.ascontiguousarray(sample["pos"], dtype=np.float32)
    vel = np.ascontiguousarray(sample["vel"], dtype=np.float32)
    n = pos.shape[0]
    file_id = np.ascontiguousarray(sample["file_id"], dtype=np.int32)
    row = np.ascontiguousarray(sample["row"], dtype=np.int64)
    meta = index_meta or {}
    nbox = int(meta.get("nbox", 4))
    nrank = int(meta.get("nrank", 15))
    files_per_rank = int(meta.get("files_per_rank", 5))
    cell_grid = int(meta.get("cell_grid", 20))
    if legacy_bmin is None:
        legacy_bmin = np.zeros((nbox ** 3 * nrank, 3), np.float32)
        legacy_bmax = np.zeros_like(legacy_bmin)
        legacy_order = False
    legacy_bmin = np.ascontiguousarray(legacy_bmin, dtype=np.float32)
    legacy_bmax = np.ascontiguousarray(legacy_bmax, dtype=np.float32)
    out_n = np.zeros(2 * nbins, np.float32)
    out_spin = np.zeros((2, nbins, 3), np.float32)
    out_vel = np.zeros((2, nbins, 3), np.float32)
    text = ctypes.create_string_buffer(nbins * 2 * 256)
    result = _HaloSpinResult()
    rc = lib.haloprop_spin_profile(
        pos.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        vel.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        file_id.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        row.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        n,
        float(halo.x), float(halo.y), float(halo.z),
        float(halo.vx), float(halo.vy), float(halo.vz),
        float(halo.mvir),
        float(redshift), float(omega_m), float(box),
        float(rmax), int(nbins), float(particle_mass),
        1 if legacy_order else 0,
        nbox, nrank, files_per_rank, cell_grid,
        legacy_bmin.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        legacy_bmax.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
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
