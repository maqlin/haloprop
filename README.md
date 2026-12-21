# cospart

cospart reads cosmological particle data, measures halo and large-scale quantities, and writes the results. Dark matter and baryons are both in scope. A new simulation needs a new reader. A new quantity needs a new function on the same particle arrays. The kernel does not change.

## Description

The work is three steps.

1. **Read.** Each simulation has its own on-disk layout, so each simulation has its own reader. The readers return the same arrays: positions in comoving Mpc/h, and velocities in the snapshot's internal units. Snapshots that are too large to scan once per halo use a cell-segment index, so a later read touches only the cells that overlap the search region. Two entry points share that index:
   - one halo, inside a chosen radius
   - a group of halos, with each cell read once
2. **Process.** A quantity is computed from those arrays. If the quantity needs bound particles, the kernel evaluates potential and kinetic energy and keeps particles with `pe > ke`. If it does not, that step is skipped. Concentration and the large-scale shells never evaluate the energy.
3. **Write.** Paths, particle options, and radial settings live in one parameter file. Each result object can write a text file.

| Call | What it computes | Bound particles |
| --- | --- | --- |
| `compute_spin_profile` | Spin in shells, default 0–4 Rvir | Only when `halo.particles` is `bound` |
| `compute_shape` | Axis lengths and axes | Only when `halo.particles` is `bound` |
| `compute_beta` | Velocity anisotropy inside Rvir | Only when `halo.particles` is `bound` |
| `compute_unbound` | Bound and unbound counts | Always |
| `compute_concentration` | `c_vmax` inside Rvir | No |
| `compute_pair_counts` | Counts in logarithmic shells | No |
| `compute_overdensity` | `N / (n_bar * V_shell) - 1` | No |

`halo.particles` is `bound` or `all`. For spin, shape, beta, and unbound counts the search radius is the comoving distance `Rvir * rmax_over_rvir * (1 + z)`. The default `rmax_over_rvir` is 4. Concentration reads only out to `Rvir * (1 + z)`. Pair-count and overdensity shells are comoving Mpc/h, default 5–12, and are not scaled by Rvir.

Python groups the quantities into three modules. `halo_prop.py` is spin, shape, beta, the bound count, and concentration, and it calls `cpp/halo_prop.cpp`. `environment.py` is the pair counts and overdensity, and it calls `cpp/environment.cpp`. `galaxy_prop.py` is the place for baryonic quantities; `cpp/galaxy_prop.cpp` is linked and still empty. The three C++ files are linked into one `libcospart.so`.

Each quantity has a `*_from_sample` function, which is the only call into its kernel, and a `compute_*` function, which only reads particles and then calls it. `properties_from_sample(..., which=[...])` runs several `*_from_sample` functions on one sample. Adding a quantity means adding those two functions in the matching module and, if the arithmetic is new, a function in the matching C++ file. The wrapper turns on the energy evaluation only when the new quantity needs bound particles.

`cpp/third_party/fast3tree.c` is from Peter Behroozi's Rockstar, copyright (C) 2010, Peter Behroozi, Stanford University. Keep the copyright header in that file.

## Installation

Install from a source checkout. The readers, `scripts/`, and `jobs/` live in the repository.

Already on the machine:

- Python >= 3.9
- g++ with OpenMP (`libgomp`)
- make

numpy and h5py are installed with the package.

```bash
git clone https://github.com/<your-username>/cospart.git
cd cospart
pip install -e .
```

`pip install -e .` runs `make` and writes `src/cospart/libcospart.so`. Python loads that library with ctypes. After a change under `cpp/`, run `make` again in the repository root.

Tests that do not read a snapshot:

```bash
pip install -e ".[test]"
pytest tests/ -q
```

## Data

Paths and options live in `config/params.json`. Copy the example once and edit it on each machine. Lines that start with `//` are comments. `config/params.json` is gitignored.

```bash
cp config/params.example.json config/params.json
```

`load_params()` reads `HALOPROP_PARAMS` when that variable is set, otherwise `config/params.json`. `open_snapshot(params)` opens the reader selected by `simulation_type` and attaches the indexes whose paths are set.

| Key | What you set |
| --- | --- |
| `simulation_type` | `TNG` today. `Colibre` is reserved |
| `particle_path` | Snapshot root directory |
| `snap` | Snapshot number |
| `halo_catalog` | Halo file. Columns `id M x y z vx vy vz`. `M` is in `1e10` Msun/h. Positions are comoving Mpc/h |
| `cell_index` | Prefix of the cell-segment index, without a suffix |
| `block_index` | Optional `.npz` of block boxes. The group reader uses it to skip a distant file. Leave it empty if you do not have it |
| `output` | Directory for text results. Empty means the current directory |
| `simulation` | Leave `box_mpc_h`, `omega_m`, and `redshift` as `null` to read the snapshot header. `particle_mass_msun_h` defaults to `4.7e7` |
| `halo` | `particles` (`bound` or `all`), `rmax_over_rvir`, `nbins`, and the shape settings |
| `environment` | Shell edges in comoving Mpc/h |

### IllustrisTNG

Set `simulation_type` to `TNG`. Files are laid out as:

```text
<particle_path>/output/snapdir_099/snap_099.0.hdf5
```

The reader currently loads dark matter, `PartType1`. Coordinates are converted from ckpc/h to comoving Mpc/h and wrapped into the box. Velocities stay in the snapshot's internal units. Gas, stars, and black holes are the same reader interface with a different particle type. They are not wired up yet.

A snapshot is too large to scan once per halo. The cell-segment index records, for each 1 Mpc/h cell, the contiguous runs `(file_id, offset, count)` of particles that fall in that cell. Build it once per snapshot. `cell_index` is the path prefix. These three files must sit beside it:

```text
<cell_index>.json
<cell_index>.cells.npy
<cell_index>.segs
```

Build on a compute node, not a login node. Point `jobs/qsub_build_cell_segments.sh` at `particle_path` and `cell_index`, then submit that script. Or run:

```bash
python scripts/build_cell_segments.py \
  --base <particle_path> \
  --snap 99 \
  --out <cell_index>
```

For TNG300-1 the dark-matter coordinates are about 190 GB (1.5625e10 particles, 12 bytes each). They are read in chunks of 4 million particles. The example job asks for 128 GB of RAM, 4 cores, and 24 hours. The finished `.segs` file is about 75 GB. Sorting needs about 110 GB of free disk for temporary files, which are removed at the end.

### FIRE

Not implemented. FIRE particle files are not Illustris HDF5 chunks, so they need their own reader. That reader has to return the same position and velocity arrays. The halo and environment functions then stay unchanged.

### Colibre

Not implemented. `simulation_type` may be set to `Colibre`. `open_snapshot` raises `NotImplementedError`. The on-disk layout is not specified yet. A reader has to supply the same position and velocity arrays as the TNG reader.

## Author & Maintainers

Maintainer: maqlin

## Running the codes

Install the package, copy `config/params.example.json` to `config/params.json`, and set the paths. Build the cell-segment index once if the three files are missing. Then either measure one halo, or read a group and measure the samples.

`jobs/*.sh` is a PBS example for one cluster. On another machine, call `scripts/*.py` from your own job script. Set `OMP_NUM_THREADS` for the force loop. Without a cell-segment index or a block index, the property functions refuse to scan the snapshot. A batch job may pass `allow_full_scan=True`.

### One halo

`compute_concentration` reads the particles inside one Rvir and does not evaluate the potential. Swap the function name for another quantity. `examples/shape.py` and `examples/spin_profile.py` follow the same pattern. `compute_shape(...).write` stores `mvir alen blen clen Ax Ay Az`. A spin profile writes one line per shell, `n Sx Sy Sz Vx Vy Vz`.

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

### A group of halos

`iter_covered_halos` reads each cell once and yields a halo when every cell overlapping its search sphere has been read. Use `velocities=False` for concentration and the shells. Spin, beta, unbound counts, and bound shape need `velocities=True`, because the energy step uses velocities. The `*_from_sample` call does not open the snapshot again.

```python
from cospart import load_params, open_snapshot, read_catalog
from cospart.io.batch import iter_covered_halos
from cospart.properties.common import search_radius
from cospart.properties.from_sample import concentration_from_sample

params = load_params("config/params.json")
snap = open_snapshot(params)
halos = read_catalog(params.paths.halo_catalog, max_rows=20)

def radius_for(halo):
    radius, _rmax, _z, _om, _box, _mass = search_radius(snap, halo, params, rmax=1.0)
    return radius

for halo, sample, status in iter_covered_halos(
    snap, halos, radius_for, velocities=False,
):
    result = concentration_from_sample(
        sample,
        halo,
        redshift=snap.header.redshift,
        omega_m=snap.header.omega_m,
        box=snap.header.box_mpc_h,
        particle_mass=params.simulation.particle_mass_msun_h,
    )
    print(halo.mvir, result.n_selected, result.cvmax)
```

The read radius has to cover every quantity computed from that sample. Concentration needs 1 Rvir. Spin, shape, beta, and unbound counts need `rmax_over_rvir` (default 4). Pair counts and overdensity need the outer shell edge, default 12 Mpc/h. For those, call `search_radius(..., rmax=None)` and pass `velocities=True` when any requested quantity needs bound particles.
