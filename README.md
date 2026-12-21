# Cospart

Portable measurements for cosmological simulations. The same halo and galaxy analysis runs on hydro and N-body snapshots. IllustrisTNG is supported. FIRE and Colibre plug in as new readers. The measurements stay put.

## Description

Cospart does three things.

1. **Read** particles from a simulation. Each code has its own files, so each code has its own reader. The arrays that come out are the same: positions in comoving Mpc/h, velocities in the snapshot units. A cell-segment index keeps a large snapshot from being scanned once per halo.
2. **Measure** a halo quantity or the large-scale density. Halo quantities follow `halo.particles`. `bound` evaluates potential and kinetic energy and keeps particles with `pe > ke`. `all` uses every particle in the radial range and skips that step. Environment quantities always use every particle.
3. **Write** the result. Paths and options live in one parameter file. Each result object writes its own text file.

| Call | Quantity | Particles |
| --- | --- | --- |
| `compute_spin_profile` | Spin, 0–4 Rvir | `bound` or `all` |
| `compute_shape` | Axis lengths and axes | `bound` or `all` |
| `compute_beta` | Velocity anisotropy inside Rvir | `bound` or `all` |
| `compute_concentration` | `c_vmax` inside Rvir | `bound` or `all` |
| `compute_unbound` | Bound and unbound counts | `bound` only |
| `compute_pair_counts` | Shell counts, 5–12 Mpc/h | all particles, physical or comoving |
| `compute_overdensity` | `N / (n_bar * V_shell) - 1` | all particles, physical or comoving |

`bound` and `all` come from `halo.particles` in the parameter file. A call can override that with `particles_mode`.

The snapshot stores comoving coordinates. Halo radii below are physical. The particle read therefore uses the comoving distance `Rvir * rmax_over_rvir * (1 + z)` for spin, shape, beta, and the unbound count, and `Rvir * (1 + z)` for concentration. The default `rmax_over_rvir` is 4. Pair-count and overdensity shells use every particle. `environment.units` is `physical` by default, so those shell edges are physical Mpc/h. Set it to `comoving` to bin the comoving separation instead. `environment.rmin_mpc_h` and `environment.rmax_mpc_h` are not scaled by Rvir. Halo and galaxy quantities stay in physical units either way.

Code is split the same way as the science. `halo_prop.py` calls `cpp/halo_prop.cpp`. `environment.py` calls `cpp/environment.cpp`. `galaxy_prop.py` is reserved for baryons and calls `cpp/galaxy_prop.cpp`, which is linked and still empty. `make` links the three files into `libcospart.so`.

A new quantity is two functions in the matching module: `*_from_sample` runs the kernel on particles already in memory, and `compute_*` only reads the snapshot and then calls it. `properties_from_sample(..., which=[...])` runs several `*_from_sample` functions on one sample.

`cpp/third_party/fast3tree.c` is from Peter Behroozi's Rockstar, copyright (C) 2010, Peter Behroozi, Stanford University. Keep that copyright header.

## Installation

Python >= 3.9, g++ with OpenMP, and make must already be on the machine. numpy and h5py are installed with the package.

```bash
git clone https://github.com/<your-username>/cospart.git
cd cospart
pip install -e .
```

That runs `make` and writes `src/cospart/libcospart.so`. After a change under `cpp/`, run `make` again in the repository root.

```bash
pip install -e ".[test]"
pytest tests/ -q
```

## Data

Copy the example parameter file and edit the paths. Lines starting with `//` are comments. `config/params.json` is not committed.

```bash
cp config/params.example.json config/params.json
```

`load_params()` reads `HALOPROP_PARAMS` when that variable is set, otherwise `config/params.json`. `open_snapshot(params)` opens the reader named by `simulation_type` and attaches any index whose path is set.

| Key | Role |
| --- | --- |
| `simulation_type` | `TNG`. `Colibre` is reserved |
| `particle_path` | Snapshot root |
| `snap` | Snapshot number |
| `halo_catalog` | `id M x y z vx vy vz`. `M` is in `1e10` Msun/h. Positions are comoving Mpc/h |
| `cell_index` | Cell-segment prefix, no suffix |
| `block_index` | Optional block boxes. Used to skip a file that misses a whole group of halos |
| `output` | Text output directory. Empty means the current directory |
| `simulation` | `null` box, Omega_m, and redshift are read from the snapshot header. Particle mass defaults to `4.7e7` |
| `halo` | `particles`, `rmax_over_rvir`, spin bins, shape settings |
| `environment` | Physical shell edges, Mpc/h |

### IllustrisTNG

`snap` in the parameter file selects the snapshot. The reader opens

```text
<particle_path>/output/snapdir_<snap>/snap_<snap>.0.hdf5
```

with `<snap>` written as three digits. Snapshot 99 is only the example in `config/params.example.json`. Any other snapshot number is the same key. Redshift, Omega_m, and the box are read from that snapshot's header unless the parameter file overrides them. The cell-segment index and the halo catalog have to be the ones built for that same snapshot.

Dark matter is `PartType1`. Stored coordinates are converted from ckpc/h to comoving Mpc/h and wrapped into the box. Every measured length is then divided by `1 + z`, so the reported quantities are physical. Gas, stars, and black holes use the same reader interface and are not connected yet.

Lengths (`Rvir`, shape axes, shell edges) are physical Mpc/h. Spin uses those physical separations and peculiar velocities in km/s. `c_vmax`, beta, and overdensity are dimensionless and are computed from the physical lengths. The same run at another redshift uses that snapshot's `z` automatically.

The cell-segment index stores, for each 1 Mpc/h cell, the runs `(file_id, offset, count)` that fall in it. Build it once per snapshot. These three files must exist:

```text
<cell_index>.json
<cell_index>.cells.npy
<cell_index>.segs
```

```bash
python scripts/build_cell_segments.py \
  --base <particle_path> \
  --snap 99 \
  --out <cell_index>
```

`jobs/qsub_build_cell_segments.sh` is a PBS example. Run it on a compute node. For TNG300-1 the dark-matter coordinates are about 190 GB and are read in chunks of 4 million particles. The example job asks for 128 GB of RAM, 4 cores, and 24 hours. The finished `.segs` file is about 75 GB. Sorting needs about 110 GB of free disk, released at the end.

### FIRE

Not implemented. A FIRE reader has to return the same position and velocity arrays. Halo, galaxy, and environment functions then stay as they are.

### Colibre

Not implemented. `simulation_type` may be `Colibre`. `open_snapshot` raises `NotImplementedError`.

## Author & Maintainers

Maintainer: maqlin

## Running the codes

Set `config/params.json`, build the cell-segment index once, then measure one halo or a group. `jobs/*.sh` is written for one cluster. Elsewhere, call `scripts/*.py` from your own job script. Set `OMP_NUM_THREADS` for the force loop. With no index attached, the measurements refuse to scan the snapshot unless `allow_full_scan=True`.

### One halo

`halo.particles` selects bound or all particles for every halo quantity, including concentration. `examples/shape.py` and `examples/spin_profile.py` follow this pattern. Shape text is `mvir alen blen clen Ax Ay Az`. Spin text is one line per shell, `n Sx Sy Sz Vx Vy Vz`.

```python
from pathlib import Path

from cospart import compute_concentration, load_params, open_snapshot, read_catalog

params = load_params("config/params.json")
snap = open_snapshot(params)
halo = read_catalog(params.paths.halo_catalog, max_rows=1)[0]
result = compute_concentration(snap, halo, params=params)
print(result.rvir, result.n_selected, result.cvmax)

out = Path(params.paths.output or ".")
out.mkdir(parents=True, exist_ok=True)
result.write(str(out / "halo0_cvmax.txt"))
```

Pass `particles_mode="all"` to use every particle inside Rvir for that call only.

### A group of halos

`iter_covered_halos` reads each cell once. Halo quantities that use bound particles need velocities in the sample. Pair counts and overdensity do not, and they still count every particle in the shell.

```python
from cospart import load_params, open_snapshot, read_catalog
from cospart.io.batch import iter_covered_halos
from cospart.properties.common import search_radius
from cospart.properties.from_sample import concentration_from_sample

params = load_params("config/params.json")
snap = open_snapshot(params)
halos = read_catalog(params.paths.halo_catalog, max_rows=20)
bound = params.halo.particles == "bound"

def radius_for(halo):
    radius, _rmax, _z, _om, _box, _mass = search_radius(snap, halo, params, rmax=1.0)
    return radius

for halo, sample, status in iter_covered_halos(
    snap, halos, radius_for, velocities=bound,
):
    result = concentration_from_sample(
        sample,
        halo,
        redshift=snap.header.redshift,
        omega_m=snap.header.omega_m,
        box=snap.header.box_mpc_h,
        particle_mass=params.simulation.particle_mass_msun_h,
        bound_only=bound,
    )
    print(halo.mvir, result.n_selected, result.cvmax)
```

Spin, shape, beta, and the unbound count need a search radius of `rmax_over_rvir` (default 4) and `velocities=True` when bound particles are requested. Pair counts and overdensity need the outer shell edge, default 12 Mpc/h, and `velocities=False`.
