# haloprop

haloprop measures dark-matter halos in a snapshot such as IllustrisTNG. Python reads the HDF5 files and a one-time cell-segment index. C++ (OpenMP) does the heavy sums. Another simulation needs a new reader, not a new kernel. Colibre is the placeholder for that reader.

改路径、生成 segment、算一个晕或一批晕，见 [QUICKSTART.md](QUICKSTART.md)。

Each quantity is its own function. A call computes that quantity and nothing else.

| Call | What it computes | Potential and kinetic energy |
| --- | --- | --- |
| `compute_spin_profile` | Spin profiles | Only if `halo.particles` is `bound`. `all` skips the split |
| `compute_unbound` | Bound and unbound counts | Yes. This call requires `particles=bound` |
| `compute_shape` | Axis lengths | Only if `halo.particles` is `bound` |
| `compute_beta` | Velocity anisotropy inside Rvir | Only if `halo.particles` is `bound` |
| `compute_concentration` | `c_vmax` inside Rvir | No |
| `compute_pair_counts` | Logarithmic shell counts | No |
| `compute_overdensity` | `N / (n_bar * V_shell) - 1` | No |

`halo.particles` is `bound` or `all`. `bound` keeps particles with `pe > ke` and evaluates the potential. `all` uses every particle in the radial range and skips the potential. `compute_unbound` always needs `bound`, because that call is the energy count. Concentration and the large-scale shells never use this switch.

## 安装

在放有这份源码的目录里安装。计算脚本、`jobs/` 和 `cpp/` 都在仓库里，所以用可编辑安装。

机器上需要先有：

- Python >= 3.9
- g++，并且带 OpenMP（`libgomp`）
- make

`pip` 会装上 numpy 和 h5py。

```bash
cd /path/to/proj_fun
pip install -e .
```

这条命令会先跑 `make`，生成 `src/haloprop/libhaloprop.so`。Python 通过 ctypes 加载它。改了 `cpp/` 之后，在仓库根目录再执行一次 `make`。

还没有源码时，先克隆再安装：

```bash
git clone https://github.com/<your-username>/haloprop.git
cd haloprop
pip install -e .
```

装好之后，改路径和计算见 [QUICKSTART.md](QUICKSTART.md)。

## Parameter file

```bash
cp config/params.example.json config/params.json
```

`config/params.json` stays on this machine and is gitignored. A `//` line is a comment and is not read. The example is filled with the Sirius TNG300-1-Dark snapshot 99 paths; change those paths on another machine. The file opens with the run inputs, then the physical settings:

| Key | What you set |
| --- | --- |
| `simulation_type` | `TNG` or `Colibre`. Colibre is reserved; its reader is not implemented yet. |
| `particle_path` | Directory of the raw particle snapshot. TNG reads `<particle_path>/output/snapdir_099/snap_099.*.hdf5`. |
| `snap` | Snapshot number. |
| `halo_catalog` | Halo file. Columns are `id M x y z vx vy vz`. |
| `cell_index` | Cell-segment prefix. The fast read. See QUICKSTART step 2. |
| `block_index` | Optional block-index `.npz`. The batch reader uses it to skip distant files. |
| `output` | Directory for text results. Empty means the current directory. |
| `simulation` | Leave `box_mpc_h`, `omega_m`, and `redshift` as `null` to read the snapshot header. `particle_mass_msun_h` is the original program's `4.7e7`; the header mass is about `4.727e7`. `catalog_mass_unit_msun_h` is the unit of the catalog mass column, `1e10`. |
| `halo` | `particles` is `bound` or `all`. `rmax_over_rvir` and `nbins` are the spin shells (default 0–4 Rvir, 16 bins). `shape_radius_over_rvir` and `shape_iterations` are the shape tensor. |
| `environment` | Shell edges in comoving Mpc/h, default 5–12 with 10 logarithmic bins. Independent of Rvir. |

`load_params()` also reads `HALOPROP_PARAMS` when that variable is set. `jobs/*.sh` is a PBS example for one cluster. On another machine, call `scripts/*.py` from your own job script.

## Usage

日常步骤在 [QUICKSTART.md](QUICKSTART.md)。下面是各性质的含义。

`TNGSnapshot` expects the Illustris layout `<base>/output/snapdir_099/snap_099.0.hdf5`. The catalog is whitespace-separated, eight columns:

```text
id  Mhalo  x  y  z  vx  vy  vz
```

`Mhalo` is in 10^10 Msun/h. Coordinates are comoving Mpc/h.

The cell-segment index is built once per snapshot. The commands and the memory request are in [QUICKSTART.md](QUICKSTART.md).

Shape only:

```python
from pathlib import Path

from haloprop import compute_shape, load_params, open_snapshot, read_catalog

params = load_params("config/params.json")
snap = open_snapshot(params)
halo = read_catalog(params.paths.halo_catalog, max_rows=1)[0]
shape = compute_shape(snap, halo, params=params)
print(shape.alen, shape.blen, shape.clen)
out = Path(params.paths.output) if params.paths.output else Path(".")
shape.write(str(out / "halo0_shape.txt"))
```

Swap `compute_shape` for `compute_spin_profile`, `compute_unbound`, `compute_concentration`, `compute_beta`, `compute_pair_counts`, or `compute_overdensity`. The same pattern is in `examples/shape.py` and `examples/spin_profile.py`.

`rmax_over_rvir` is a multiple of Rvir, default 4. For spin, unbound, shape, and beta the search radius is the comoving distance `Rvir * rmax * (1 + z)`. Concentration reads only out to one Rvir and does not build a tree. `profile.n[0]` is the bound count in each spin shell and `profile.n[1]` is unbound. `profile.spin` and `profile.vel` have shape `(2, nbins, 3)`. Each line of `profile.text` is `n Sx Sy Sz Vx Vy Vz`.

`compute_shape(...).write` stores `mvir alen blen clen Ax Ay Az`. Shape uses the reduced inertia tensor of bound particles and a Jacobi eigen-decomposition, inside `shape_radius_over_rvir` (default 1) but with the potential evaluated on the `rmax` sample. Concentration uses 100 radial bins and the `Vmax / Vvir` fit from `cope_TNG_spin.cpp`. Beta uses bound particles inside Rvir.

Large-scale bins are logarithmic from `rmin_mpc_h` to `rmax_mpc_h` (default 5 to 12, 10 bins) and are not scaled by Rvir or by `(1 + z)`. `compute_pair_counts` writes the shell counts, which is what `cope_TNG_2pcf.cpp` wrote. `compute_overdensity` writes `N / (n_bar * V_shell) - 1`, with `n_bar` taken from the snapshot header.

Without an index, these functions refuse to scan the snapshot. A batch job may pass `allow_full_scan=True`. Set `OMP_NUM_THREADS` for the Barnes-Hut loop.

## Third-party code

`cpp/third_party/fast3tree.c` is from Peter Behroozi's Rockstar, copyright (C) 2010, Peter Behroozi, Stanford University. Keep the copyright header in that file.

## Batch jobs

`jobs/` contains two PBS examples: one builds the block index, one measures the first catalog halo. The directories in those scripts belong to one cluster. Change them, or ignore the scripts and call `scripts/*.py` with your own paths.

## Tests

Checks that do not read a snapshot:

```bash
pip install -e ".[test]"
pytest tests/ -q
```

`tests/test_tng_conversion.py` opens a local TNG file and a gadget file. It fails when that data is absent. The other tests do not need it.

## Layout

| Path | Role |
| --- | --- |
| `config/params.example.json` | Paths, masses, and radial bins |
| `src/haloprop/params.py` | Loader for that file |
| `QUICKSTART.md` | Paths, the segment index, one halo, a halo sample |
| `src/haloprop/io/tng.py` | TNG HDF5 reader |
| `src/haloprop/io/cellseg.py` | 1 Mpc/h cell-segment index |
| `src/haloprop/io/batch.py` | Read one set of cells for many halos |
| `src/haloprop/io/spatial.py` | Optional block boxes for skipping distant files |
| `src/haloprop/properties/spin.py` | Spin profile |
| `src/haloprop/properties/unbound.py` | Bound and unbound counts |
| `src/haloprop/properties/concentration.py` | `c_vmax` |
| `src/haloprop/properties/shape.py` | Axis lengths and axes |
| `src/haloprop/properties/beta.py` | Velocity anisotropy |
| `src/haloprop/properties/environment.py` | Shell counts or overdensity |
| `src/haloprop/_native.py` | ctypes loader for `libhaloprop.so` |
| `cpp/spin_kernel.cpp` | Barnes-Hut, halo properties, shell counts |
| `cpp/third_party/fast3tree.c` | Peter Behroozi's tree |
| `scripts/build_cell_segments.py` | One-time cell-segment build |
| `scripts/build_block_index.py` | Optional block-index build |
| `examples/` | Short runnable examples |
