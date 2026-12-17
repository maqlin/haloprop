"""Small checks that do not scan the snapshot."""

import numpy as np

from haloprop import _native
from haloprop.catalog import Halo
from haloprop.cosmology import rvir_from_mvir
from haloprop.io.base import tng_position_to_mpc
from haloprop.io.spatial import aabb_overlaps_sphere


def test_rvir_matches_cpp():
    z = 2.220446049250313e-16
    om = 0.3089
    mvir = 125528.58 * 1e10
    py = rvir_from_mvir(z, om, mvir)
    cpp = _native.rvir(z, om, mvir)
    assert py == cpp


def test_aabb_catches_halo_block():
    center = np.array([43.727013, 48.81498, 147.62007])
    bmin = np.array([[43.5, 48.6, 147.4]], dtype=np.float64)
    bmax = np.array([[43.9, 49.0, 147.9]], dtype=np.float64)
    assert aabb_overlaps_sphere(center, 0.5, bmin, bmax, 205.0)[0]
    far_min = np.array([[10.0, 10.0, 10.0]])
    far_max = np.array([[12.0, 12.0, 12.0]])
    assert not aabb_overlaps_sphere(center, 0.5, far_min, far_max, 205.0)[0]


def test_periodic_aabb():
    center = np.array([0.2, 10.0, 10.0])
    bmin = np.array([[204.5, 9.0, 9.0]])
    bmax = np.array([[204.9, 11.0, 11.0]])
    assert aabb_overlaps_sphere(center, 1.0, bmin, bmax, 205.0)[0]


def test_position_conversion_literal():
    raw = np.array([[43727.0382984, 48815.63438174, 147620.16825645]])
    got = tng_position_to_mpc(raw)[0]
    assert got.tobytes() == np.array([43.7270393371582, 48.81563186645508, 147.62017822265625], np.float32).tobytes()


def test_kernel_runs_on_a_handful_of_particles():
    rng = np.random.default_rng(0)
    pos = rng.random((30, 3), dtype=np.float64).astype(np.float32) * np.float32(0.2) + np.float32(43.7)
    vel = rng.normal(size=(30, 3)).astype(np.float32) * np.float32(100)
    sample = {
        "pos": pos,
        "vel": vel,
        "file_id": np.zeros(30, np.int32),
        "row": np.arange(30, dtype=np.int64),
    }
    halo = Halo(-1, 125528.58, 43.727013, 48.81498, 147.62007, 451.07, 427.40, -246.02)
    out = _native.spin_profile(
        sample, halo, redshift=2.220446049250313e-16, omega_m=0.3089, box=205.0,
        legacy_order=False,
    )
    assert out["n"].shape == (2, 16)
    assert out["text"].count("\n") == 32
    again = _native.spin_profile(
        sample, halo, redshift=2.220446049250313e-16, omega_m=0.3089, box=205.0,
        legacy_order=False,
    )
    assert out["text"] == again["text"]
