"""Small checks that do not scan the snapshot."""

import numpy as np

from cospart import _native
from cospart.catalog import Halo
from cospart.cosmology import rvir_from_mvir
from cospart.io.base import tng_position_to_mpc
from cospart.io.spatial import aabb_overlaps_sphere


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
    )
    assert out["n"].shape == (2, 16)
    assert out["text"].count("\n") == 32
    again = _native.spin_profile(
        sample, halo, redshift=2.220446049250313e-16, omega_m=0.3089, box=205.0,
    )
    assert out["text"] == again["text"]


def test_each_property_is_its_own_call():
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
    kwargs = dict(redshift=2.220446049250313e-16, omega_m=0.3089, box=205.0)
    spin = _native.spin_profile(sample, halo, **kwargs)
    counts = _native.unbound(sample, halo, **kwargs)
    assert counts["n_bound"] == spin["n_bound"]
    assert counts["n_unbound"] == spin["n_unbound"]
    formed = _native.shape(sample, halo, **kwargs)
    assert formed["a_axis"].shape == (3,)
    assert np.isfinite(formed["alen"])
    anisotropy = _native.beta(sample, halo, **kwargs)
    assert np.isfinite(anisotropy["beta"])
    conc = _native.concentration(pos, halo, redshift=kwargs["redshift"], omega_m=kwargs["omega_m"], box=kwargs["box"])
    assert np.isfinite(conc["cvmax"])
    assert conc["n_selected"] <= spin["n_selected"]
    center = np.array([43.727013, 48.81498, 147.62007], np.float32)
    near = {
        "pos": center + np.array([[0.01, 0.0, 0.0], [0.02, 0.01, 0.0]], np.float32),
        "vel": np.zeros((2, 3), np.float32),
        "file_id": np.zeros(2, np.int32),
        "row": np.arange(2, dtype=np.int64),
    }
    every = _native.spin_profile(near, halo, bound_only=False, **kwargs)
    assert every["n_selected"] == 2
    assert every["n_bound"] == 2
    assert every["n_unbound"] == 0
    formed_all = _native.shape(near, halo, bound_only=False, **kwargs)
    assert np.isfinite(formed_all["alen"])


def test_environment_log_shells():
    halo = Halo(0, 1.0, 50.0, 50.0, 50.0, 0.0, 0.0, 0.0)
    radius = np.float32(6.0)
    pos = np.array([[50.0 + float(radius), 50.0, 50.0], [50.0, 50.0, 50.0]], np.float32)
    rmin = np.float32(5.0)
    rmax = np.float32(12.0)
    nbins = 10
    n_logint = np.float32(nbins) / np.log10(rmax / rmin)
    expect = int(n_logint * np.log10(radius / rmin))
    count, delta = _native.environment(
        pos, halo, box=100.0, rmin=float(rmin), rmax=float(rmax), nbins=nbins, n_particles=1000,
    )
    assert count.sum() == 1.0
    assert count[expect] == 1.0
    edges = 5.0 * (12.0 / 5.0) ** (np.arange(nbins + 1) / nbins)
    volume = 4.0 / 3.0 * np.pi * (edges[expect + 1] ** 3 - edges[expect] ** 3)
    nbar = 1000.0 / 100.0 ** 3
    assert np.isclose(delta[expect], 1.0 / (nbar * volume) - 1.0)


def test_params_example_has_separate_sections():
    from pathlib import Path

    from cospart.params import load_params

    path = Path(__file__).resolve().parents[1] / "config" / "params.example.json"
    params = load_params(str(path))
    assert params.halo.rmax_over_rvir == 4.0
    assert params.halo.nbins == 16
    assert params.environment.rmin_mpc_h == 5.0
    assert params.environment.rmax_mpc_h == 12.0
    assert params.environment.nbins == 10
    assert params.environment.units == "physical"
    assert params.simulation.particle_mass_msun_h == 4.7e7
    assert params.simulation.box_mpc_h is None
    assert params.halo.particles == "bound"
    assert params.paths.simulation_type == "TNG"
    assert params.paths.snap == 99
    assert params.paths.particle_path == "/hscratch/maqlin/TNG300-1-Dark"
    assert params.paths.block_index.endswith("snap099_block_index.npz")
    assert params.paths.cell_index.endswith("snap099_cell_segments")
