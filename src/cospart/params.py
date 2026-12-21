"""Run settings that change between machines and simulations.

Copy ``config/params.example.json`` to ``config/params.json``. The first
keys choose TNG or Colibre and name the particle snapshot, halo catalog,
block index, and output directory. Lines starting with ``//`` are comments.
Box size, redshift and Omega_m stay null unless you need to override the
snapshot header. ``particle_mass_msun_h`` is the mass used inside the
potential; 4.7e7 is the original program's value.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional


@dataclass(frozen=True)
class SimulationParams:
    name: str = "TNG300-1-Dark"
    box_mpc_h: Optional[float] = None
    omega_m: Optional[float] = None
    redshift: Optional[float] = None
    particle_mass_msun_h: float = 4.7e7
    catalog_mass_unit_msun_h: float = 1.0e10


@dataclass(frozen=True)
class HaloParams:
    particles: str = "bound"
    rmin_over_rvir: float = 0.0
    rmax_over_rvir: float = 4.0
    nbins: int = 16
    shape_radius_over_rvir: float = 1.0
    shape_iterations: int = 50


@dataclass(frozen=True)
class EnvironmentParams:
    rmin_mpc_h: float = 5.0
    rmax_mpc_h: float = 12.0
    nbins: int = 10
    binning: str = "log"
    units: str = "physical"


@dataclass(frozen=True)
class PathParams:
    simulation_type: str = "TNG"
    particle_path: str = ""
    snap: int = 99
    halo_catalog: str = ""
    block_index: str = ""
    cell_index: str = ""
    output: str = ""


@dataclass(frozen=True)
class Params:
    simulation: SimulationParams = SimulationParams()
    halo: HaloParams = HaloParams()
    environment: EnvironmentParams = EnvironmentParams()
    paths: PathParams = PathParams()


def default_params() -> Params:
    return Params()


def _optional_float(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    return float(value)


def load_params(path: Optional[str] = None) -> Params:
    """Load a JSON parameter file.

    ``//`` comments are allowed. Keys whose names start with ``_`` are notes
    and are ignored. Search order when ``path`` is omitted: ``HALOPROP_PARAMS``,
    ``./config/params.json``, then the example shipped with a source checkout.
    A missing file returns :func:`default_params`.
    """
    chosen = _resolve_path(path)
    if chosen is None:
        return default_params()
    with open(chosen, "r", encoding="utf-8") as handle:
        raw = json.loads(_strip_json_comments(handle.read()))
    raw = {key: value for key, value in raw.items() if not str(key).startswith("_")}
    simulation = _section(raw.get("simulation", {}))
    halo = _section(raw.get("halo", {}))
    environment = _section(raw.get("environment", {}))
    legacy = _section(raw.get("paths", {}))
    particles = str(halo.get("particles", "bound"))
    if particles not in ("bound", "all"):
        raise ValueError("halo.particles must be 'bound' or 'all'")
    simulation_type = _simulation_type(raw.get("simulation_type", legacy.get("simulation_type", "TNG")))
    return Params(
        simulation=SimulationParams(
            name=str(simulation.get("name", "simulation")),
            box_mpc_h=_optional_float(simulation.get("box_mpc_h")),
            omega_m=_optional_float(simulation.get("omega_m")),
            redshift=_optional_float(simulation.get("redshift")),
            particle_mass_msun_h=float(simulation.get("particle_mass_msun_h", 4.7e7)),
            catalog_mass_unit_msun_h=float(simulation.get("catalog_mass_unit_msun_h", 1.0e10)),
        ),
        halo=HaloParams(
            particles=particles,
            rmin_over_rvir=float(halo.get("rmin_over_rvir", 0.0)),
            rmax_over_rvir=float(halo.get("rmax_over_rvir", 4.0)),
            nbins=int(halo.get("nbins", 16)),
            shape_radius_over_rvir=float(halo.get("shape_radius_over_rvir", 1.0)),
            shape_iterations=int(halo.get("shape_iterations", 50)),
        ),
        environment=EnvironmentParams(
            rmin_mpc_h=float(environment.get("rmin_mpc_h", 5.0)),
            rmax_mpc_h=float(environment.get("rmax_mpc_h", 12.0)),
            nbins=int(environment.get("nbins", 10)),
            binning=str(environment.get("binning", "log")),
            units=_shell_units(environment.get("units", "physical")),
        ),
        paths=PathParams(
            simulation_type=simulation_type,
            particle_path=str(_first(raw, legacy, "particle_path", "snapshot_base")),
            snap=int(_first(raw, legacy, "snap", default=99)),
            halo_catalog=str(_first(raw, legacy, "halo_catalog", "catalog")),
            block_index=str(_first(raw, legacy, "block_index")),
            cell_index=str(_first(raw, legacy, "cell_index")),
            output=str(_first(raw, legacy, "output")),
        ),
    )


def open_snapshot(params: Params):
    """Open the snapshot named by ``simulation_type`` and attach its index.

    ``TNG`` reads Illustris HDF5. ``Colibre`` is accepted in the parameter
    file and raises ``NotImplementedError`` until that reader exists. A
    ``cell_index`` prefix attaches the cell-segment grid. A ``block_index``
    attaches the block boxes. Either one is enough for a single halo. Both
    empty leaves the snapshot without an index.
    """
    from cospart.io.colibre import ColibreSnapshot
    from cospart.io.tng import TNGSnapshot

    kind = params.paths.simulation_type
    base = params.paths.particle_path
    snap = params.paths.snap
    if kind == "TNG":
        snapshot = TNGSnapshot(base, snap)
    else:
        snapshot = ColibreSnapshot(base, snap)
    if params.paths.cell_index:
        snapshot.attach_cell_index(params.paths.cell_index)
    if params.paths.block_index:
        snapshot.attach_index(params.paths.block_index)
    return snapshot


def _section(value: Any) -> dict:
    if not isinstance(value, dict):
        return {}
    return {key: item for key, item in value.items() if not str(key).startswith("_")}


def _first(raw: dict, legacy: dict, key: str, old_key: Optional[str] = None, default: Any = "") -> Any:
    if key in raw:
        return raw[key]
    if key in legacy:
        return legacy[key]
    if old_key and old_key in legacy:
        return legacy[old_key]
    if old_key and old_key in raw:
        return raw[old_key]
    return default


def _shell_units(value: Any) -> str:
    text = str(value).strip().lower()
    if text in ("physical", "comoving"):
        return text
    raise ValueError("environment.units must be 'physical' or 'comoving'")


def _simulation_type(value: Any) -> str:
    text = str(value).strip().lower()
    if text == "tng":
        return "TNG"
    if text == "colibre":
        return "Colibre"
    raise ValueError("simulation_type must be 'TNG' or 'Colibre'")


def _strip_json_comments(text: str) -> str:
    """Remove ``//`` line comments and ``/* */`` block comments outside strings."""
    out: list[str] = []
    i = 0
    n = len(text)
    in_string = False
    escape = False
    while i < n:
        ch = text[i]
        if in_string:
            out.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            i += 2
            while i < n and text[i] not in "\n\r":
                i += 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            i += 2
            while i + 1 < n and not (text[i] == "*" and text[i + 1] == "/"):
                i += 1
            i = min(i + 2, n)
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _resolve_path(path: Optional[str]) -> Optional[Path]:
    if path:
        return Path(path)
    env = os.environ.get("HALOPROP_PARAMS")
    if env:
        return Path(env)
    candidates = [
        Path.cwd() / "config" / "params.json",
        Path(__file__).resolve().parents[2] / "config" / "params.json",
        Path(__file__).resolve().parents[2] / "config" / "params.example.json",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None
