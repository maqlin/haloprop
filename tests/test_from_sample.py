"""Property adapters over an in-memory sample. No snapshot is opened."""

import inspect
import tempfile
from pathlib import Path

import numpy as np
import pytest

from haloprop import _native
from haloprop.catalog import Halo
from haloprop.properties.beta import HaloBeta
from haloprop.properties.concentration import Concentration
from haloprop.properties.environment import Overdensity, PairCounts
from haloprop.properties.from_sample import (
    beta_from_sample,
    concentration_from_sample,
    overdensity_from_sample,
    pair_counts_from_sample,
    properties_from_sample,
    shape_from_sample,
    spin_profile_from_sample,
    unbound_from_sample,
)
from haloprop.properties.shape import HaloShape
from haloprop.properties.spin import SpinProfile
from haloprop.properties.unbound import UnboundCount

Z = 2.220446049250313e-16
OM = 0.3089
BOX = 205.0
COSMO = dict(redshift=Z, omega_m=OM, box=BOX)


def _halo():
    return Halo(-1, 125528.58, 43.727013, 48.81498, 147.62007, 451.07, 427.40, -246.02)


def _sample(velocities=True):
    rng = np.random.default_rng(0)
    pos = rng.random((30, 3), dtype=np.float64).astype(np.float32) * np.float32(0.2) + np.float32(43.7)
    sample = {
        "pos": pos,
        "file_id": np.zeros(30, np.int32),
        "row": np.arange(30, dtype=np.int64),
    }
    if velocities:
        sample["vel"] = rng.normal(size=(30, 3)).astype(np.float32) * np.float32(100)
    return sample


def _near(halo):
    center = np.array([halo.x, halo.y, halo.z], np.float32)
    return {
        "pos": center + np.array([[0.01, 0.0, 0.0], [0.02, 0.01, 0.0]], np.float32),
        "vel": np.zeros((2, 3), np.float32),
        "file_id": np.zeros(2, np.int32),
        "row": np.arange(2, dtype=np.int64),
    }


def _positions_only(sample):
    return {key: sample[key] for key in ("pos", "file_id", "row")}


def test_spin_profile_from_sample_matches_native():
    sample = _sample()
    halo = _halo()
    profile = spin_profile_from_sample(sample, halo, **COSMO)
    native = _native.spin_profile(sample, halo, **COSMO)
    assert isinstance(profile, SpinProfile)
    assert profile.text == native["text"]
    assert np.array_equal(profile.n, native["n"])
    assert np.array_equal(profile.spin, native["spin"])
    assert np.array_equal(profile.vel, native["vel"])
    assert profile.n_selected == native["n_selected"]
    assert profile.n_bound == native["n_bound"]
    assert profile.n_unbound == native["n_unbound"]
    assert profile.rvir == native["rvir"]
    rvir = _native.rvir(Z, OM, halo.mvir * 1.0e10)
    assert profile.radius_comoving == rvir * 4.0 * (1.0 + Z)
    narrower = spin_profile_from_sample(sample, halo, rmax=2.0, **COSMO)
    assert narrower.radius_comoving == rvir * 2.0 * (1.0 + Z)
    assert narrower.text == _native.spin_profile(sample, halo, rmax=2.0, **COSMO)["text"]


def test_shape_beta_and_unbound_match_native():
    sample = _sample()
    halo = _halo()
    formed = shape_from_sample(sample, halo, **COSMO)
    formed_native = _native.shape(sample, halo, **COSMO)
    assert isinstance(formed, HaloShape)
    assert formed.mvir == float(halo.mvir)
    assert formed.alen == formed_native["alen"]
    assert formed.blen == formed_native["blen"]
    assert formed.clen == formed_native["clen"]
    assert np.array_equal(formed.a_axis, formed_native["a_axis"])
    assert formed.rvir == formed_native["rvir"]
    assert formed.n_selected == formed_native["n_selected"]

    anisotropy = beta_from_sample(sample, halo, **COSMO)
    beta_native = _native.beta(sample, halo, **COSMO)
    assert isinstance(anisotropy, HaloBeta)
    assert anisotropy.beta == beta_native["beta"]
    assert anisotropy.rvir == beta_native["rvir"]
    assert anisotropy.n_selected == beta_native["n_selected"]

    counts = unbound_from_sample(sample, halo, **COSMO)
    unbound_native = _native.unbound(sample, halo, **COSMO)
    assert isinstance(counts, UnboundCount)
    assert counts.n_bound == unbound_native["n_bound"]
    assert counts.n_unbound == unbound_native["n_unbound"]
    assert counts.n_selected == unbound_native["n_selected"]
    spin = spin_profile_from_sample(sample, halo, **COSMO)
    assert (counts.n_bound, counts.n_unbound) == (spin.n_bound, spin.n_unbound)


def test_two_particle_sample_without_a_snapshot():
    halo = _halo()
    near = _near(halo)
    every = spin_profile_from_sample(near, halo, bound_only=False, **COSMO)
    native = _native.spin_profile(near, halo, bound_only=False, **COSMO)
    assert every.n_selected == 2
    assert every.n_bound == 2
    assert every.n_unbound == 0
    assert every.text == native["text"]
    formed = shape_from_sample(near, halo, bound_only=False, **COSMO)
    assert formed.alen == _native.shape(near, halo, bound_only=False, **COSMO)["alen"]
    assert formed.mvir == float(halo.mvir)


def test_concentration_uses_positions_only():
    sample = _sample()
    halo = _halo()
    positions = _positions_only(sample)
    got = concentration_from_sample(positions, halo, **COSMO)
    native = _native.concentration(positions["pos"], halo, redshift=Z, omega_m=OM, box=BOX)
    assert isinstance(got, Concentration)
    assert got.cvmax == native["cvmax"]
    assert got.n_selected == native["n_selected"]
    assert got.rvir == native["rvir"]
    with_velocity = concentration_from_sample(sample, halo, **COSMO)
    assert with_velocity.cvmax == got.cvmax


def test_pair_counts_and_overdensity_match_native():
    halo = Halo(0, 1.0, 50.0, 50.0, 50.0, 0.0, 0.0, 0.0)
    radius = np.float32(6.0)
    pos = np.array([[50.0 + float(radius), 50.0, 50.0], [50.0, 50.0, 50.0]], np.float32)
    sample = {
        "pos": pos,
        "file_id": np.zeros(2, np.int32),
        "row": np.arange(2, dtype=np.int64),
    }
    rmin = 5.0
    rmax = 12.0
    nbins = 10
    n_particles = 1000
    count_native, delta_native = _native.environment(
        pos, halo, box=100.0, rmin=rmin, rmax=rmax, nbins=nbins, n_particles=n_particles,
    )
    counts = pair_counts_from_sample(
        sample, halo, box=100.0, rmin=rmin, rmax=rmax, nbins=nbins, n_particles=n_particles,
    )
    delta = overdensity_from_sample(
        sample, halo, box=100.0, rmin=rmin, rmax=rmax, nbins=nbins, n_particles=n_particles,
    )
    assert isinstance(counts, PairCounts)
    assert isinstance(delta, Overdensity)
    assert np.array_equal(counts.count, count_native)
    assert np.array_equal(delta.delta, delta_native)
    assert counts.rmin_mpc_h == rmin
    assert counts.rmax_mpc_h == rmax
    n_logint = np.float32(nbins) / np.log10(np.float32(rmax) / np.float32(rmin))
    expect = int(n_logint * np.log10(radius / np.float32(rmin)))
    assert counts.count[expect] == 1.0
    edges = rmin * (rmax / rmin) ** (np.arange(nbins + 1) / nbins)
    assert np.allclose(counts.edges_mpc_h, edges)
    volume = 4.0 / 3.0 * np.pi * (edges[expect + 1] ** 3 - edges[expect] ** 3)
    nbar = n_particles / 100.0 ** 3
    assert np.isclose(delta.delta[expect], 1.0 / (nbar * volume) - 1.0)


def test_missing_velocity_names_the_quantity():
    sample = _positions_only(_sample())
    halo = _halo()
    with pytest.raises(ValueError, match="spin"):
        spin_profile_from_sample(sample, halo, **COSMO)
    with pytest.raises(ValueError, match="beta"):
        beta_from_sample(sample, halo, **COSMO)
    with pytest.raises(ValueError, match="unbound"):
        unbound_from_sample(sample, halo, **COSMO)
    with pytest.raises(ValueError, match="shape"):
        shape_from_sample(sample, halo, bound_only=True, **COSMO)
    formed = shape_from_sample(sample, halo, bound_only=False, **COSMO)
    assert formed.alen == _native.shape(sample, halo, bound_only=False, **COSMO)["alen"]


def test_properties_from_sample_computes_only_requested_names():
    sample = _sample()
    halo = _halo()
    out = properties_from_sample(sample, halo, which=["beta", "unbound"], **COSMO)
    assert set(out) == {"beta", "unbound"}
    assert isinstance(out["beta"], HaloBeta)
    assert isinstance(out["unbound"], UnboundCount)
    assert out["beta"].beta == beta_from_sample(sample, halo, **COSMO).beta
    assert out["unbound"].n_bound == unbound_from_sample(sample, halo, **COSMO).n_bound
    assert out["beta"].beta == _native.beta(sample, halo, **COSMO)["beta"]


def test_properties_from_sample_shells():
    halo = Halo(0, 1.0, 50.0, 50.0, 50.0, 0.0, 0.0, 0.0)
    pos = np.array([[56.0, 50.0, 50.0], [50.0, 50.0, 50.0]], np.float32)
    sample = {"pos": pos, "file_id": np.zeros(2, np.int32), "row": np.arange(2, dtype=np.int64)}
    out = properties_from_sample(
        sample, halo, redshift=0.0, omega_m=0.3, box=100.0,
        which={"pair_counts", "overdensity"},
        shell_rmin=5.0, shell_rmax=12.0, shell_nbins=10, n_particles=1000,
    )
    direct = pair_counts_from_sample(
        sample, halo, box=100.0, rmin=5.0, rmax=12.0, nbins=10, n_particles=1000,
    )
    assert set(out) == {"pair_counts", "overdensity"}
    assert np.array_equal(out["pair_counts"].count, direct.count)
    assert np.array_equal(out["overdensity"].delta, overdensity_from_sample(
        sample, halo, box=100.0, rmin=5.0, rmax=12.0, nbins=10, n_particles=1000,
    ).delta)


def test_missing_velocity_does_not_compute_other_quantities(monkeypatch):
    calls = []

    def boom(*_args, **_kwargs):
        calls.append("concentration")
        raise AssertionError("concentration was computed")

    monkeypatch.setattr(_native, "concentration", boom)
    sample = _positions_only(_sample())
    with pytest.raises(ValueError, match="spin"):
        properties_from_sample(
            sample, _halo(), which=["concentration", "spin"], **COSMO,
        )
    assert calls == []


def test_missing_shell_arguments_do_not_compute_spin(monkeypatch):
    calls = []
    real = _native.spin_profile

    def spy(*args, **kwargs):
        calls.append("spin")
        return real(*args, **kwargs)

    monkeypatch.setattr(_native, "spin_profile", spy)
    with pytest.raises(ValueError, match="shell_rmin"):
        properties_from_sample(
            _sample(), _halo(), which=["spin", "pair_counts"], **COSMO,
        )
    assert calls == []


def test_shape_is_not_computed_when_beta_needs_velocity(monkeypatch):
    calls = []

    def boom(*_args, **_kwargs):
        calls.append("shape")
        raise AssertionError("shape was computed")

    monkeypatch.setattr(_native, "shape", boom)
    with pytest.raises(ValueError, match="beta"):
        properties_from_sample(
            _positions_only(_sample()), _halo(), which=["shape", "beta"],
            bound_only=False, **COSMO,
        )
    assert calls == []


def test_which_is_required_and_unknown_names_fail():
    sample = _sample()
    halo = _halo()
    with pytest.raises(TypeError):
        properties_from_sample(sample, halo, **COSMO)
    with pytest.raises(ValueError, match="which is required"):
        properties_from_sample(sample, halo, which=None, **COSMO)
    with pytest.raises(TypeError, match="not a string"):
        properties_from_sample(sample, halo, which="spin", **COSMO)
    with pytest.raises(ValueError, match="unknown property"):
        properties_from_sample(sample, halo, which={"mass"}, **COSMO)
    assert properties_from_sample(sample, halo, which=[], **COSMO) == {}


def test_adapters_have_no_snapshot_parameter_and_write():
    for function in (
        spin_profile_from_sample,
        shape_from_sample,
        beta_from_sample,
        unbound_from_sample,
        concentration_from_sample,
        pair_counts_from_sample,
        overdensity_from_sample,
        properties_from_sample,
    ):
        assert "snapshot" not in inspect.signature(function).parameters
    sample = _sample()
    halo = _halo()
    profile = spin_profile_from_sample(sample, halo, **COSMO)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "spin.txt"
        profile.write(str(path))
        assert path.read_text(encoding="utf-8") == profile.text


def test_existing_single_halo_functions_still_take_a_snapshot():
    from haloprop import (
        compute_beta,
        compute_concentration,
        compute_overdensity,
        compute_pair_counts,
        compute_shape,
        compute_spin_profile,
        compute_unbound,
    )

    for function in (
        compute_spin_profile,
        compute_shape,
        compute_beta,
        compute_unbound,
        compute_concentration,
        compute_pair_counts,
        compute_overdensity,
    ):
        parameters = tuple(inspect.signature(function).parameters)
        assert parameters[0] == "snapshot"
        assert parameters[1] == "halo"
