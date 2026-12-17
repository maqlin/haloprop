# haloprop

haloprop 在 IllustrisTNG 这类暗物质 snapshot 上计算晕的束缚与非束缚粒子数，以及 spin 剖面。Python 负责读取 HDF5 和一次性建好的块包围盒索引；C++（OpenMP）用 Barnes-Hut 计算动能、势能、bound / unbound 和径向剖面。坐标和速度换成同一套单位后，换一套模拟只需要换读取器。

## 依赖

安装 Python 包时会一并安装：

- Python >= 3.9
- numpy
- h5py

编译 C++ 核还需要系统上已有的工具（pip 不会安装它们）：

- g++，并且支持 OpenMP（需要能链接 `libgomp`）
- make

## 安装

克隆仓库后在源码目录执行：

```bash
git clone https://github.com/<你的用户名>/haloprop.git
cd haloprop
pip install .
```

`pip install .` 会调用 `make` 生成 `libhaloprop.so`，并把这个库装到和 `haloprop/_native.py` 相同的目录。程序通过 ctypes 从这里加载它。

改 Python 代码时可以用可编辑安装，改完不用重装：

```bash
pip install -e .
```

改过 `cpp/` 之后，在仓库根目录重新执行 `make`。

只想安装库、手头已经有一份源码时，同样是 `pip install .`。从 GitHub 直接安装库可以写成：

```bash
pip install "git+https://github.com/<你的用户名>/haloprop.git"
```

建块索引的脚本留在仓库里，不放进 site-packages。需要建索引时请使用克隆下来的那份源码。

## 使用

先给 snapshot 挂上块索引，再读一个晕的星表，然后调用 `compute_spin_profile`。

`TNGSnapshot` 要求 Illustris 的目录布局：`<base>/output/snapdir_099/snap_099.0.hdf5`。星表是空白分隔的文本，每行八列：

```text
id  Mhalo  x  y  z  vx  vy  vz
```

`Mhalo` 的单位是 10^10 Msun/h，坐标是共动 Mpc/h。

块索引每个 snapshot 只建一次。这一步会把该 snapshot 的暗物质坐标完整读一遍：

```bash
python scripts/build_block_index.py \
  --base /path/to/TNG \
  --snap 99 \
  --out /path/to/snap99_block_index.npz
```

算一个晕：

```python
from haloprop import TNGSnapshot, read_catalog, compute_spin_profile

snap = TNGSnapshot("/path/to/TNG", snap=99)
snap.attach_index("/path/to/snap99_block_index.npz")
halo = read_catalog("/path/to/halo_catalog.txt", max_rows=1)[0]
profile = compute_spin_profile(snap, halo, rmax=4.0, nbins=16)
print(profile.n_bound, profile.n_unbound, profile.rvir)
profile.write("halo0.txt")
```

同一段调用写在 `examples/spin_profile.py`。把三个路径改成自己的数据后再运行。

`rmax` 是相对 Rvir 的倍数，默认 4。搜索球的半径是共动距离 `Rvir * rmax * (1 + z)`。`profile.n[0]` 是各 bound shell 的粒子数，`profile.n[1]` 是 unbound。`profile.spin` 和 `profile.vel` 的形状是 `(2, nbins, 3)`。`profile.text` 的每一行是 `n Sx Sy Sz Vx Vy Vz`。

没有挂上索引时，`compute_spin_profile` 不会扫整份 snapshot。只有批处理作业才应传入 `allow_full_scan=True`。粒子质量默认 `4.7e7` Msun/h，与原先 C++ 程序中的字面量一致。并行线程数用环境变量 `OMP_NUM_THREADS`。

## 第三方代码

`cpp/third_party/fast3tree.c` 来自 Peter Behroozi 的 Rockstar，版权为 (C) 2010, Peter Behroozi, Stanford University。请保留文件头里的版权声明。

## 批量作业

`jobs/` 里有两份 PBS 示例：一份建块索引，一份对星表中的一个晕计算剖面。脚本里的目录属于某一台集群，换环境时请改成自己的路径。

## 测试

不读 snapshot 的检查：

```bash
pip install -e ".[test]"
pytest tests/ -q
```

`tests/test_tng_conversion.py` 会打开本机上的 TNG 与 gadget 文件。没有这份数据时，该测试会失败，其余测试不依赖它。

## 目录

| 路径 | 作用 |
| --- | --- |
| `src/haloprop/io/tng.py` | 读取 TNG HDF5 |
| `src/haloprop/io/spatial.py` | 块索引的建立和球查询 |
| `src/haloprop/properties/spin.py` | `compute_spin_profile` |
| `src/haloprop/_native.py` | ctypes 加载 `libhaloprop.so` |
| `cpp/spin_kernel.cpp` | Barnes-Hut、bound 判定、spin 剖面 |
| `cpp/third_party/fast3tree.c` | Peter Behroozi 的树代码 |
| `scripts/build_block_index.py` | 一次性建块索引 |
| `examples/spin_profile.py` | 上面的最小例子 |
