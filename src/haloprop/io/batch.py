"""Tile scheduler that reads snapshot cells once for many halos.

Single-halo queries stay on ``TNGSnapshot.query_sphere``. Import this
iterator from ``haloprop.io.batch``.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field

import numpy as np

from haloprop.io.base import tng_position_to_mpc, wrap_box
from haloprop.io.cellseg import cell_ids_for_sphere
from haloprop.io.spatial import aabb_overlaps_sphere

# Yielded once every cell overlapping the halo's search sphere has been read.
COMPLETE = "complete"


@dataclass
class BatchReadStats:
    """Counts from one batch read. Far files are rejected before HDF5 is opened."""

    segments_skipped: int = 0
    segments_read: int = 0
    particles_read: int = 0
    particles_kept: int = 0
    files_in_index: int = 0
    files_far_in_index: int = 0
    files_read_ids: set = field(default_factory=set)
    files_skipped_ids: set = field(default_factory=set)

    @property
    def files_skipped(self) -> int:
        """Files whose every block misses every halo sphere. They are not opened."""
        return int(self.files_far_in_index)

    @property
    def files_read(self) -> int:
        return len(self.files_read_ids)


def iter_covered_halos(
    snapshot_or_cell_index,
    halos,
    radius_for_halo,
    *,
    velocities: bool = True,
    tile_cells: int = 4,
    box: float | None = None,
    nside: int | None = None,
    cell_size: float | None = None,
    read_cells: Callable | None = None,
    stats: BatchReadStats | None = None,
) -> Iterator[tuple[object, dict[str, np.ndarray], str]]:
    """Yield each halo once its search sphere has been fully read.

    ``snapshot_or_cell_index`` is a ``TNGSnapshot`` after
    ``attach_cell_index``. The attached index is the on-disk cell-segment
    grid (TNG300-1 snapshot 99: 1 Mpc/h cells, 205 Mpc/h box). This function
    does not build that index. ``halos`` is the sample. ``radius_for_halo``
    is the comoving search radius in Mpc/h: a callable
    ``radius_for_halo(halo)``, one number used for every halo, or a sequence
    with one radius per halo.

    The box is walked in tiles of ``tile_cells`` cells on a side, origin
    first, with x changing fastest, then y, then z. Cells a halo still
    needs are read once per tile and scattered into that halo. Raw cell
    arrays are dropped after the scatter. A halo is complete when every
    cell overlapping its search sphere, including cells reached by a
    periodic wrap, has been ingested. The iterator then yields
    ``(halo, sample, "complete")`` and drops the buffer. A halo that only
    overlaps the tile is not yielded. Its particles and the set of cells
    still missing stay until a later tile finishes it.

    ``sample`` follows ``query_sphere``. ``pos`` is float32 ``(N, 3)`` in
    comoving Mpc/h, wrapped into ``[0, box)``. ``vel`` is included when
    ``velocities`` is true and omitted otherwise. ``file_id`` and ``row``
    are the snapshot location of each kept particle. A particle is kept
    when its periodic distance to the halo center is ``<= radius``. A
    finished halo with no such particles yields empty arrays.

    ``read_cells(cell_ids, velocities)`` replaces the HDF5 reader. It maps
    a linear cell id ``x + nside * (y + nside * z)`` to arrays in those
    same units and may omit empty cells. Geometry then comes from ``box``,
    ``nside``, and ``cell_size``, or from ``box_mpc_h``, ``nside``,
    ``cell_size_mpc_h``, or ``meta`` on the source.

    Cells whose cube cannot meet any search sphere are not walked. When the
    snapshot also has a block index attached, a segment is dropped before
    HDF5 is opened if the block that contains it misses every halo sphere.
    A file is not opened when every one of its blocks misses. ``stats``
    receives the file, segment, and particle counts; the same line is printed
    when the iterator finishes.
    """
    tile_cells = int(tile_cells)
    if tile_cells < 1:
        raise ValueError("tile_cells must be >= 1")
    source = snapshot_or_cell_index
    _check_source(source, read_cells)
    box_size = _lookup_box(source, box)
    grid_nside = _lookup_nside(source, nside)
    grid_cell = _lookup_cell_size(source, cell_size)
    if box_size <= 0.0 or grid_cell <= 0.0 or grid_nside < 1:
        raise ValueError("box, cell_size, and nside must be positive")
    if abs(grid_nside * grid_cell - box_size) > 1.0e-4:
        raise ValueError(
            f"cell grid {grid_nside} * {grid_cell} does not match box {box_size}"
        )
    halo_list = list(halos)
    radii = _radii_for(radius_for_halo, halo_list)
    states: list[_Partial | None] = []
    centers: list[np.ndarray] = []
    checked: list[float] = []
    for index, (halo, radius) in enumerate(zip(halo_list, radii)):
        radius = _check_radius(radius, index)
        center = _center_of(halo)
        cells = _cells_overlapping_sphere(center, radius, box_size, grid_cell, grid_nside)
        states.append(_Partial(halo, center, radius, cells))
        centers.append(center)
        checked.append(radius)
    if stats is None and read_cells is None and getattr(source, "index", None) is not None:
        stats = BatchReadStats()
    center_arr = np.stack(centers) if centers else np.zeros((0, 3), dtype=np.float64)
    reader = _bind_reader(source, read_cells, center_arr, np.asarray(checked, dtype=np.float64), stats)
    return _walk(states, reader, box_size, grid_nside, tile_cells, velocities, stats)


class _Partial:
    __slots__ = (
        "halo",
        "center",
        "radius",
        "radius2",
        "needed",
        "pos_parts",
        "vel_parts",
        "file_parts",
        "row_parts",
    )

    def __init__(self, halo, center: np.ndarray, radius: float, cells: np.ndarray):
        self.halo = halo
        self.center = center
        self.radius = radius
        self.radius2 = radius * radius
        self.needed = {int(cell) for cell in np.asarray(cells).tolist()}
        self.pos_parts: list[np.ndarray] = []
        self.vel_parts: list[np.ndarray] = []
        self.file_parts: list[np.ndarray] = []
        self.row_parts: list[np.ndarray] = []


def _check_source(source, read_cells) -> None:
    if read_cells is not None:
        if not callable(read_cells):
            raise TypeError("read_cells must be callable")
        return
    if source is not None and callable(getattr(source, "read_cells", None)):
        return
    if source is not None and getattr(source, "cell_index", None) is not None:
        return
    if source is not None and (hasattr(source, "cell_index") or hasattr(source, "header")):
        raise RuntimeError(
            "No cell-segment index is attached. Call snapshot.attach_cell_index() "
            "before iter_covered_halos()."
        )
    raise TypeError(
        "expected a TNGSnapshot with attach_cell_index(), or an object with read_cells()"
    )


def _bind_reader(source, read_cells: Callable | None, centers, radii, stats) -> Callable:
    _check_source(source, read_cells)
    if read_cells is not None:
        return read_cells
    if source is not None and callable(getattr(source, "read_cells", None)):
        return source.read_cells
    return _snapshot_reader(source, centers, radii, stats)


def _snapshot_reader(snapshot, centers, radii, stats) -> Callable:
    gate = None
    index = getattr(snapshot, "index", None)
    if index is not None and len(centers):
        gate = _BlockGate(index, centers, radii, float(snapshot.header.box_mpc_h))
        if stats is not None:
            stats.files_in_index = gate.files_in_index
            stats.files_far_in_index = gate.files_far_in_index

    def read_cells(cell_ids, velocities: bool):
        return _read_indexed_cells(snapshot, cell_ids, velocities, gate=gate, stats=stats)

    return read_cells


def _meta_of(obj) -> dict | None:
    if obj is None:
        return None
    meta = getattr(obj, "meta", None)
    if isinstance(meta, dict):
        return meta
    return None


def _lookup_box(source, override) -> float:
    if override is not None:
        return float(override)
    header = getattr(source, "header", None)
    if header is not None and getattr(header, "box_mpc_h", None) is not None:
        return float(header.box_mpc_h)
    for obj in (getattr(source, "cell_index", None), source):
        meta = _meta_of(obj)
        if meta is not None and "box_mpc_h" in meta:
            return float(meta["box_mpc_h"])
    if getattr(source, "box_mpc_h", None) is not None:
        return float(source.box_mpc_h)
    raise TypeError("box size is missing; pass box=")


def _lookup_nside(source, override) -> int:
    if override is not None:
        return int(override)
    for obj in (getattr(source, "cell_index", None), source):
        meta = _meta_of(obj)
        if meta is not None and "nside" in meta:
            return int(meta["nside"])
    if getattr(source, "nside", None) is not None:
        return int(source.nside)
    raise TypeError("nside is missing; pass nside= or attach a cell-segment index")


def _lookup_cell_size(source, override) -> float:
    if override is not None:
        return float(override)
    for obj in (getattr(source, "cell_index", None), source):
        meta = _meta_of(obj)
        if meta is not None and "cell_size_mpc_h" in meta:
            return float(meta["cell_size_mpc_h"])
    for name in ("cell_size_mpc_h", "cell_size"):
        if getattr(source, name, None) is not None:
            return float(getattr(source, name))
    raise TypeError("cell_size is missing; pass cell_size= or attach a cell-segment index")


def _is_scalar_radius(value) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return False
    return isinstance(value, (int, float, np.integer, np.floating))


def _radii_for(radius_for_halo, halos: list) -> list[float]:
    if _is_scalar_radius(radius_for_halo):
        return [float(radius_for_halo)] * len(halos)
    if callable(radius_for_halo):
        return [float(radius_for_halo(halo)) for halo in halos]
    if isinstance(radius_for_halo, (str, bytes)):
        raise TypeError("radius_for_halo must be a number, a sequence of numbers, or a callable")
    try:
        values = [float(item) for item in radius_for_halo]
    except TypeError as exc:
        raise TypeError(
            "radius_for_halo must be a number, a sequence of numbers, or a callable"
        ) from exc
    if len(values) != len(halos):
        raise ValueError(f"radius_for_halo has length {len(values)} for {len(halos)} halos")
    return values


def _check_radius(radius: float, halo_index: int) -> float:
    if not math.isfinite(radius) or radius < 0.0:
        raise ValueError(f"halo {halo_index} search radius must be finite and >= 0, got {radius}")
    return float(radius)


def _center_of(halo) -> np.ndarray:
    if hasattr(halo, "center"):
        center = np.asarray(halo.center, dtype=np.float64)
    else:
        center = np.array([halo.x, halo.y, halo.z], dtype=np.float64)
    if center.shape != (3,):
        raise ValueError("halo center must have shape (3,)")
    return center


def _cells_overlapping_sphere(center, radius, box, cell_size, nside) -> np.ndarray:
    """Cells whose cube meets the periodic sphere. The cube test is only a candidate list."""
    cells = cell_ids_for_sphere(center, radius, box, cell_size, nside)
    if cells.size == 0:
        return cells
    side = int(nside)
    linear = np.asarray(cells, dtype=np.int64)
    x = linear % side
    y = (linear // side) % side
    z = linear // (side * side)
    origin = np.column_stack((x, y, z)).astype(np.float64) * float(cell_size)
    hit = aabb_overlaps_sphere(center, float(radius), origin, origin + float(cell_size), float(box))
    return cells[hit]


def _group_tiles(states: list[_Partial | None], nside: int, tile_cells: int) -> list[list[int]]:
    """Needed cells grouped by tile, in x-fastest spatial order."""
    groups: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    seen: set[int] = set()
    area = nside * nside
    for state in states:
        if state is None:
            continue
        for cell in state.needed:
            if cell in seen:
                continue
            seen.add(cell)
            x = cell % nside
            y = (cell // nside) % nside
            z = cell // area
            groups[(z // tile_cells, y // tile_cells, x // tile_cells)].append(cell)
    tiles = []
    for key in sorted(groups):
        cells = groups[key]
        cells.sort()
        tiles.append(cells)
    return tiles


def _waiters(states: list[_Partial | None]) -> dict[int, list[int]]:
    waiters: dict[int, list[int]] = defaultdict(list)
    for index, state in enumerate(states):
        if state is None:
            continue
        for cell in state.needed:
            waiters[cell].append(index)
    return waiters


def _walk(states, reader, box: float, nside: int, tile_cells: int, velocities: bool, stats=None):
    try:
        for index, state in enumerate(states):
            if state is not None and not state.needed:
                yield _emit(states, index, velocities)
        tiles = _group_tiles(states, nside, tile_cells)
        waiters = _waiters(states)
        for wanted in tiles:
            loaded = _as_loaded(reader(wanted, velocities))
            try:
                _scatter(states, waiters, wanted, loaded, box, velocities, stats)
            finally:
                loaded.clear()
            for index, state in enumerate(states):
                if state is not None and not state.needed:
                    yield _emit(states, index, velocities)
        missing = sum(state is not None for state in states)
        if missing:
            raise RuntimeError(f"{missing} halos were still missing cells after every tile")
    finally:
        _report_read_stats(stats)


def _emit(states, index: int, velocities: bool):
    state = states[index]
    halo = state.halo
    sample = _assemble(state, velocities)
    state.pos_parts.clear()
    state.vel_parts.clear()
    state.file_parts.clear()
    state.row_parts.clear()
    state.needed.clear()
    states[index] = None
    return halo, sample, COMPLETE


def _as_loaded(payload) -> dict[int, Mapping]:
    if not payload:
        return {}
    return {int(key): value for key, value in payload.items()}


def _scatter(states, waiters, wanted, loaded, box: float, velocities: bool, stats=None) -> None:
    for cell in wanted:
        sample = loaded.get(cell)
        for halo_index in waiters.get(cell, ()):
            state = states[halo_index]
            if state is None or cell not in state.needed:
                continue
            if sample is not None:
                _take(state, sample, box, velocities, stats)
            state.needed.discard(cell)


def _take(state: _Partial, cell_sample: Mapping, box: float, velocities: bool, stats=None) -> None:
    pos = np.asarray(cell_sample["pos"], dtype=np.float32)
    if pos.size == 0:
        return
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ValueError("cell positions must have shape (N, 3)")
    mask = _in_sphere(pos, state.center, state.radius2, box)
    if not np.any(mask):
        return
    if stats is not None:
        stats.particles_kept += int(mask.sum())
    state.pos_parts.append(np.asarray(pos[mask], dtype=np.float32).copy())
    state.file_parts.append(np.asarray(cell_sample["file_id"], dtype=np.int32)[mask].copy())
    state.row_parts.append(np.asarray(cell_sample["row"], dtype=np.int64)[mask].copy())
    if velocities:
        vel = np.asarray(cell_sample["vel"], dtype=np.float32)
        state.vel_parts.append(np.asarray(vel[mask], dtype=np.float32).copy())


def _in_sphere(pos: np.ndarray, center: np.ndarray, radius2: float, box: float) -> np.ndarray:
    delta = np.asarray(pos, dtype=np.float64) - center
    delta -= box * np.round(delta / box)
    return np.einsum("ij,ij->i", delta, delta) <= radius2


def _assemble(state: _Partial, velocities: bool) -> dict[str, np.ndarray]:
    if not state.pos_parts:
        return _empty_sample(velocities)
    sample = {
        "pos": np.concatenate(state.pos_parts),
        "file_id": np.concatenate(state.file_parts),
        "row": np.concatenate(state.row_parts),
    }
    if velocities:
        sample["vel"] = np.concatenate(state.vel_parts)
    return sample


def _empty_sample(velocities: bool) -> dict[str, np.ndarray]:
    sample = {
        "pos": np.zeros((0, 3), np.float32),
        "file_id": np.zeros(0, np.int32),
        "row": np.zeros(0, np.int64),
    }
    if velocities:
        sample["vel"] = np.zeros((0, 3), np.float32)
    return sample


def _segment_block_hits(starts, counts, block_offset, block_count, block_near):
    """Whether each segment overlaps a block that meets some halo sphere.

    ``covered`` is false when the segment falls in no indexed block. Those
    segments are kept: the index cannot prove they are far.
    """
    starts = np.asarray(starts, dtype=np.int64)
    counts = np.asarray(counts, dtype=np.int64)
    n = int(starts.shape[0])
    hit = np.zeros(n, dtype=bool)
    covered = np.zeros(n, dtype=bool)
    n_blocks = int(block_offset.shape[0])
    if n == 0 or n_blocks == 0:
        return hit, covered
    pos = np.searchsorted(block_offset, starts, side="right") - 1
    ends = starts + counts
    width = int(block_count[block_count > 0].min()) if np.any(block_count > 0) else 1
    longest = int(counts.max()) if n else 0
    span = min(n_blocks, longest // max(width, 1) + 2)
    for delta in range(span):
        idx = pos + delta
        valid = (idx >= 0) & (idx < n_blocks)
        if not np.any(valid):
            continue
        chosen = np.flatnonzero(valid)
        block = idx[chosen]
        b0 = block_offset[block]
        b1 = b0 + block_count[block]
        s0 = starts[chosen]
        overlaps = (s0 < b1) & (b0 < ends[chosen])
        if not np.any(overlaps):
            continue
        covered[chosen] |= overlaps
        hit[chosen] |= overlaps & block_near[block]
    return hit, covered


class _BlockGate:
    """Block AABBs for the halos in one batch. Used only by the batch reader."""

    def __init__(self, index, centers, radii, box: float):
        centers = np.asarray(centers, dtype=np.float64)
        radii = np.asarray(radii, dtype=np.float64).reshape(-1)
        if centers.ndim != 2 or centers.shape[1] != 3 or radii.shape[0] != centers.shape[0]:
            raise ValueError("centers must have shape (N, 3) and radii length N")
        bmin = np.asarray(index.bmin)
        bmax = np.asarray(index.bmax)
        near = np.zeros(bmin.shape[0], dtype=bool)
        box = float(box)
        for center, radius in zip(centers, radii):
            near |= aabb_overlaps_sphere(center, float(radius), bmin, bmax, box)
        file_id = np.asarray(index.file_id)
        order = np.lexsort((np.asarray(index.offset), file_id))
        file_id = file_id[order]
        offset = np.asarray(index.offset, dtype=np.int64)[order]
        count = np.asarray(index.count, dtype=np.int64)[order]
        near = near[order]
        self._order_offset = offset
        self._order_count = count
        self._order_near = near
        self.tables: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self.all_far: dict[int, bool] = {}
        if file_id.size:
            change = np.empty(file_id.shape[0], dtype=bool)
            change[0] = True
            change[1:] = file_id[1:] != file_id[:-1]
            starts = np.flatnonzero(change)
            ends = np.empty_like(starts)
            ends[:-1] = starts[1:]
            ends[-1] = file_id.shape[0]
            for start, end in zip(starts.tolist(), ends.tolist()):
                fid = int(file_id[start])
                block_near = near[start:end]
                self.tables[fid] = (offset[start:end], count[start:end], block_near)
                self.all_far[fid] = not bool(block_near.any())
        self.files_in_index = len(self.tables)
        self.files_far_in_index = sum(1 for flag in self.all_far.values() if flag)

    def mask(self, file_id, offset, count, stats: BatchReadStats) -> np.ndarray:
        """False for segments that cannot fall in any halo sphere."""
        file_id = np.asarray(file_id)
        n = int(file_id.shape[0])
        keep = np.ones(n, dtype=bool)
        if n == 0:
            return keep
        fids = file_id.astype(np.int64, copy=False)
        far_ids = [fid for fid, flag in self.all_far.items() if flag]
        if far_ids:
            far = np.isin(fids, np.asarray(far_ids, dtype=np.int64))
            if np.any(far):
                for fid in np.unique(fids[far]).tolist():
                    stats.files_skipped_ids.add(int(fid))
                keep[far] = False
        remain = np.flatnonzero(keep)
        if remain.size:
            order = np.argsort(fids[remain], kind="mergesort")
            remain = remain[order]
            grouped = fids[remain]
            cuts = np.flatnonzero(np.diff(grouped)) + 1
            bounds = np.concatenate([
                np.zeros(1, dtype=np.int64),
                cuts.astype(np.int64, copy=False),
                np.asarray([grouped.shape[0]], dtype=np.int64),
            ])
            offset = np.asarray(offset)
            count = np.asarray(count)
            for index in range(bounds.size - 1):
                start = int(bounds[index])
                end = int(bounds[index + 1])
                fid = int(grouped[start])
                if self.all_far.get(fid, False):
                    continue
                table = self.tables.get(fid)
                if table is None:
                    continue
                rows = remain[start:end]
                hit, covered = _segment_block_hits(
                    offset[rows], count[rows], table[0], table[1], table[2],
                )
                drop = covered & ~hit
                if np.any(drop):
                    keep[rows[drop]] = False
        stats.segments_skipped += int(n - int(keep.sum()))
        return keep


def _kept_groups(cell, file_id, offset, count, gate, stats):
    """Coalesced ranges to read. Far files and far blocks are already gone."""
    if gate is not None:
        if stats is None:
            stats = BatchReadStats()
        stats.files_in_index = gate.files_in_index
        stats.files_far_in_index = gate.files_far_in_index
        keep = gate.mask(file_id, offset, count, stats)
        if not np.any(keep):
            return []
        cell = cell[keep]
        file_id = file_id[keep]
        offset = offset[keep]
        count = count[keep]
    return _coalesce_segments(cell, file_id, offset, count)


def _report_read_stats(stats: BatchReadStats | None) -> None:
    if stats is None:
        return
    if (
        stats.files_in_index == 0
        and stats.segments_read == 0
        and stats.segments_skipped == 0
        and stats.particles_kept == 0
    ):
        return
    print(
        "batch io "
        f"files_skipped={stats.files_skipped} "
        f"segments_skipped={stats.segments_skipped} "
        f"segments_read={stats.segments_read} "
        f"particles_read={stats.particles_read} "
        f"particles_kept={stats.particles_kept} "
        f"files_read={stats.files_read}",
        flush=True,
    )


def _read_indexed_cells(snapshot, cell_ids, velocities: bool, gate=None, stats=None) -> dict[int, dict[str, np.ndarray]]:
    """Read particles for these cells from the attached segment index.

    Empty cells are omitted. Segments whose block misses every halo sphere
    are dropped before HDF5 is opened. A file is not opened when every block
    misses. Surviving segments are coalesced when they touch in the same file.
    """
    import h5py

    decoded = _decode_segments(snapshot.cell_index, cell_ids)
    if decoded is None:
        return {}
    groups = _kept_groups(*decoded, gate, stats)
    if not groups:
        return {}
    box = float(snapshot.header.box_mpc_h)
    buckets: dict[int, dict[str, list]] = {}
    handle = None
    current = None
    try:
        for file_id, start, length, pieces in groups:
            if stats is not None:
                stats.files_read_ids.add(int(file_id))
                stats.segments_read += len(pieces)
                stats.particles_read += int(length)
            if file_id != current:
                if handle is not None:
                    handle.close()
                path = snapshot.snapdir / f"snap_{int(snapshot.snap):03d}.{file_id}.hdf5"
                handle = h5py.File(path, "r")
                current = file_id
            raw = handle["PartType1/Coordinates"][start:start + length]
            pos = wrap_box(tng_position_to_mpc(raw), box)
            vel = None
            if velocities:
                vel = np.asarray(
                    handle["PartType1/Velocities"][start:start + length],
                    dtype=np.float32,
                )
            for cell, piece_start, piece_len in pieces:
                local = piece_start - start
                sl = slice(local, local + piece_len)
                bucket = buckets.get(cell)
                if bucket is None:
                    bucket = {"pos": [], "file_id": [], "row": []}
                    if velocities:
                        bucket["vel"] = []
                    buckets[cell] = bucket
                bucket["pos"].append(pos[sl])
                bucket["file_id"].append(np.full(piece_len, file_id, dtype=np.int32))
                bucket["row"].append(np.arange(piece_start, piece_start + piece_len, dtype=np.int64))
                if velocities:
                    bucket["vel"].append(vel[sl])
    finally:
        if handle is not None:
            handle.close()
    out: dict[int, dict[str, np.ndarray]] = {}
    for cell, bucket in buckets.items():
        sample = {
            "pos": np.concatenate(bucket["pos"]),
            "file_id": np.concatenate(bucket["file_id"]),
            "row": np.concatenate(bucket["row"]),
        }
        if velocities:
            sample["vel"] = np.concatenate(bucket["vel"])
        out[cell] = sample
    return out


def _decode_segments(index, cell_ids):
    cells = []
    files = []
    offsets = []
    counts = []
    cell_ptr = index.cells
    segs = index.segs
    for cell in cell_ids:
        cell = int(cell)
        start = int(cell_ptr[cell])
        end = int(cell_ptr[cell + 1])
        if end <= start:
            continue
        packed = np.asarray(segs[start:end], dtype=np.uint64)
        n_seg = int(packed.shape[0])
        cells.append(np.full(n_seg, cell, dtype=np.int64))
        offsets.append((packed & np.uint64(0xFFFFFFFF)).astype(np.int64))
        counts.append(((packed >> np.uint64(32)) & np.uint64(0xFFFF)).astype(np.int64))
        files.append(((packed >> np.uint64(48)) & np.uint64(0xFF)).astype(np.int32))
    if not cells:
        return None
    return (
        np.concatenate(cells),
        np.concatenate(files),
        np.concatenate(offsets),
        np.concatenate(counts),
    )


def _coalesce_segments(cell, file_id, offset, count):
    """Merge ranges that touch in one file, keeping each piece's cell id."""
    order = np.lexsort((offset, file_id))
    cell = cell[order]
    file_id = file_id[order]
    offset = offset[order]
    count = count[order]
    groups = []
    for index in range(int(cell.shape[0])):
        fid = int(file_id[index])
        start = int(offset[index])
        length = int(count[index])
        cid = int(cell[index])
        if length <= 0:
            continue
        if groups and groups[-1][0] == fid and start <= groups[-1][1] + groups[-1][2]:
            group_end = groups[-1][1] + groups[-1][2]
            new_end = group_end if group_end >= start + length else start + length
            groups[-1][2] = new_end - groups[-1][1]
            groups[-1][3].append((cid, start, length))
            continue
        groups.append([fid, start, length, [(cid, start, length)]])
    return groups
