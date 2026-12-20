# 上手

安装见 [README.md](README.md) 的「安装」。下面从改路径开始。

## 1. 改成本机路径

```bash
cp config/params.example.json config/params.json
```

`config/params.json` 不进 git。以 `//` 开头的行是注释。至少改这几项：

| 键 | 填什么 |
| --- | --- |
| `particle_path` | 快照根目录。程序读取 `<particle_path>/output/snapdir_099/snap_099.*.hdf5` |
| `snap` | 快照编号，TNG300-1 常用 99 |
| `halo_catalog` | 晕表。空格分隔：`id M x y z vx vy vz`。`M` 的单位是 `1e10` Msun/h |
| `cell_index` | segment 索引的前缀，不带后缀。见下一步 |
| `output` | 结果文本目录。留空则写到当前目录 |

`box_mpc_h`、`omega_m`、`redshift` 保持 `null`，从快照头读取。势能里用的粒子质量是 `particle_mass_msun_h`，默认 `4.7e7`。

`block_index` 可以留空。它只在一批晕一起读的时候，用来跳过整块都远离这组晕的文件。单个晕的读取靠 `cell_index`。

## 2. 检查 segment 索引

segment 把每个 1 Mpc/h 格子里的粒子记成若干段 `(文件, 起点, 个数)`。之后一个晕只读它的搜索球碰到的格子，不用扫完整份快照。每个快照只生成一次。

`cell_index` 指向的前缀旁边要有三个文件：

```text
<cell_index>.json
<cell_index>.cells.npy
<cell_index>.segs
```

例如配置里是 `.../snap099_cell_segments`，就检查这三个名字。三个都在，直接做第 3 步。

缺任何一个，就在计算节点上生成，不要在登录节点跑。先把 `jobs/qsub_build_cell_segments.sh` 里的快照路径和 `--out` 改成上面的 `particle_path` 和 `cell_index`，然后：

```bash
qsub jobs/qsub_build_cell_segments.sh
```

TNG300-1 暗物质坐标大约 190 GB（1.5625×10^10 个粒子，每个 12 字节）。程序按 400 万粒子一块读，不会把这 190 GB 一次放进内存。这份作业申请 **128 GB 内存、4 核、24 小时**。写完的 `.segs` 大约 75 GB；排序时的临时文件还要大约 110 GB 空闲磁盘，结束后会删掉。

这个作业脚本在索引写完后，还会对目录最后一颗晕算一次 beta，用来和旧结果对照。只想建索引时，单独跑：

```bash
python scripts/build_cell_segments.py \
  --base <particle_path> \
  --snap <snap> \
  --out <cell_index>
```

## 3. 一个晕

`open_snapshot` 会按配置挂上 segment 索引。下面每个函数只算自己那一项。

```python
from pathlib import Path

from haloprop import (
    compute_concentration,
    compute_shape,
    compute_spin_profile,
    load_params,
    open_snapshot,
    read_catalog,
)

params = load_params("config/params.json")
snap = open_snapshot(params)
halo = read_catalog(params.paths.halo_catalog, max_rows=1)[0]

concentration = compute_concentration(snap, halo, params=params)
shape = compute_shape(snap, halo, params=params)
profile = compute_spin_profile(snap, halo, params=params)

out = Path(params.paths.output or ".")
out.mkdir(parents=True, exist_ok=True)
concentration.write(str(out / "halo0_cvmax.txt"))
shape.write(str(out / "halo0_shape.txt"))
profile.write(str(out / "halo0_spin.txt"))
```

自旋、形状、beta、束缚计数的搜索半径是共动 `Rvir * rmax_over_rvir * (1+z)`，默认 `rmax_over_rvir = 4`。浓度只用 `Rvir * (1+z)`，不算势能。把 `compute_shape` 换成 `compute_beta`、`compute_unbound`、`compute_pair_counts` 或 `compute_overdensity` 即可。`halo.particles` 为 `bound` 时用势能丢掉非束缚粒子；`all` 使用半径内的全部粒子。

## 4. 一批晕

多个晕一起读时，同一个格子只读一次。半径按你要的性质来：浓度用 1 Rvir；自旋、形状、beta、束缚计数用配置里的 `rmax_over_rvir`。粒子读进内存之后，用 `*_from_sample`，不再读盘。

```python
from haloprop import load_params, open_snapshot, read_catalog
from haloprop.io.batch import iter_covered_halos
from haloprop.properties.common import search_radius
from haloprop.properties.from_sample import concentration_from_sample, spin_profile_from_sample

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

自旋需要速度，搜索半径用默认的 4 Rvir，并且 `velocities=True`：

```python
def radius_for(halo):
    radius, _rmax, _z, _om, _box, _mass = search_radius(snap, halo, params, rmax=None)
    return radius


for halo, sample, status in iter_covered_halos(snap, halos, radius_for, velocities=True):
    profile = spin_profile_from_sample(
        sample,
        halo,
        redshift=snap.header.redshift,
        omega_m=snap.header.omega_m,
        box=snap.header.box_mpc_h,
        rmax=params.halo.rmax_over_rvir,
        nbins=params.halo.nbins,
        particle_mass=params.simulation.particle_mass_msun_h,
        bound_only=(params.halo.particles == "bound"),
    )
    print(halo.mvir, profile.n_selected, profile.n_bound)
```

同一份已经读好的样本上，还可以调用 `shape_from_sample`、`beta_from_sample`、`unbound_from_sample`。形状在 `bound` 时、以及 beta 和束缚计数，都需要样本里有 `vel`。壳层计数和过密度用 `pair_counts_from_sample`、`overdensity_from_sample`，半径是配置里的共动 Mpc/h，不乘 Rvir。一次要算好几项时，用 `properties_from_sample(..., which=[...])`。
