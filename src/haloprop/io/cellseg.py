"""Coarse grid of contiguous particle segments.

TNG300-1 snapshot 99 is only partly in spatial order. A fixed 65536-particle
AABB is the whole box for the later files, so a small halo still reads about
1e9 particles. This index keeps the HDF5 files unchanged and records, for each
1 Mpc/h cell, the contiguous ``(file_id, offset, count)`` runs that land in it.

A run ends when the next particle falls in a different cell, or when the run
reaches ``MAX_COUNT`` (the count is stored in 16 bits). Periodic wrapping
splits itself: the two sides of the box fall in different cells.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from haloprop.io.base import tng_position_to_mpc, wrap_box

MAX_COUNT = 65535
N_BUCKETS = 64
BUCKET_DTYPE = np.dtype([
    ("cell", "<u4"),
    ("offset", "<u4"),
    ("count", "<u2"),
    ("file_id", "u1"),
    ("pad", "u1"),
])


def _linear_cell(cell: np.ndarray, nside: int) -> np.ndarray:
    side = np.int32(nside)
    return cell[:, 0] + side * (cell[:, 1] + side * cell[:, 2])


def cell_ids_for_sphere(center: np.ndarray, radius: float, box: float, cell_size: float, nside: int) -> np.ndarray:
    """Cells touched by a periodic sphere of the given radius."""
    center = np.asarray(center, dtype=np.float64)
    span: list[list[int]] = []
    for dim in range(3):
        lo = math.floor((center[dim] - radius) / cell_size)
        hi = math.floor((center[dim] + radius) / cell_size)
        if hi - lo + 1 >= nside:
            span.append(list(range(nside)))
        else:
            span.append([int(i % nside) for i in range(lo, hi + 1)])
    cells = [
        x + nside * (y + nside * z)
        for x in span[0]
        for y in span[1]
        for z in span[2]
    ]
    return np.unique(np.asarray(cells, dtype=np.int64))


def _run_bounds(cid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    change = np.empty(cid.shape[0], dtype=bool)
    change[0] = True
    change[1:] = cid[1:] != cid[:-1]
    starts = np.flatnonzero(change).astype(np.int64)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = cid.shape[0]
    return starts, ends - starts


def _split_long(starts: np.ndarray, lengths: np.ndarray, max_count: int) -> tuple[np.ndarray, np.ndarray]:
    if lengths.size == 0 or int(lengths.max()) <= max_count:
        return starts, lengths
    pieces = (lengths + max_count - 1) // max_count
    total = int(pieces.sum())
    out_starts = np.empty(total, dtype=np.int64)
    out_lengths = np.empty(total, dtype=np.int64)
    cursor = 0
    for start, length, n_pieces in zip(starts.tolist(), lengths.tolist(), pieces.tolist()):
        remain = int(length)
        pos = int(start)
        for _ in range(int(n_pieces)):
            take = max_count if remain > max_count else remain
            out_starts[cursor] = pos
            out_lengths[cursor] = take
            pos += take
            remain -= take
            cursor += 1
    return out_starts, out_lengths


def feed_chunk(
    cid: np.ndarray,
    base_offset: int,
    pending: tuple[int, int, int] | None,
    max_count: int = MAX_COUNT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int, int] | None]:
    """Turn one chunk of cell ids into completed segments.

    ``pending`` is ``(cell, offset, count)`` for a run that may continue in
    the next chunk of the same file. Returns cell, offset, and count arrays
    plus the new pending run. Offsets are absolute positions in the file.
    """
    empty_cell = np.empty(0, dtype=np.int64)
    empty_count = np.empty(0, dtype=np.int64)
    if cid.size == 0:
        return empty_cell, empty_cell, empty_count, pending

    starts, lengths = _run_bounds(cid)
    emitted: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    def emit_one(cell: int, offset: int, count: int) -> None:
        emitted.append((
            np.asarray([cell], dtype=np.int64),
            np.asarray([offset], dtype=np.int64),
            np.asarray([count], dtype=np.int64),
        ))

    def emit_runs(run_starts: np.ndarray, run_lengths: np.ndarray) -> None:
        if run_starts.size == 0:
            return
        emitted.append((
            cid[run_starts].astype(np.int64, copy=False),
            base_offset + run_starts,
            run_lengths.astype(np.int64, copy=False),
        ))

    if pending is not None and int(cid[0]) == pending[0]:
        room = max_count - pending[2]
        take = room if int(lengths[0]) > room else int(lengths[0])
        new_count = pending[2] + take
        if take == int(lengths[0]) and new_count < max_count:
            pending = (pending[0], pending[1], new_count)
            starts = starts[1:]
            lengths = lengths[1:]
            if starts.size == 0:
                return empty_cell, empty_cell, empty_count, pending
            emit_one(*pending)
            pending = None
        else:
            emit_one(pending[0], pending[1], max_count)
            pending = None
            if take == int(lengths[0]):
                starts = starts[1:]
                lengths = lengths[1:]
            else:
                starts = starts.copy()
                lengths = lengths.copy()
                starts[0] = int(starts[0]) + take
                lengths[0] = int(lengths[0]) - take
    elif pending is not None:
        emit_one(*pending)
        pending = None

    if starts.size:
        starts, lengths = _split_long(starts, lengths, max_count)
        if int(starts[-1] + lengths[-1]) == int(cid.shape[0]):
            pending = (
                int(cid[int(starts[-1])]),
                int(base_offset + int(starts[-1])),
                int(lengths[-1]),
            )
            starts = starts[:-1]
            lengths = lengths[:-1]
        emit_runs(starts, lengths)

    if not emitted:
        return empty_cell, empty_cell, empty_count, pending
    return (
        np.concatenate([item[0] for item in emitted]),
        np.concatenate([item[1] for item in emitted]),
        np.concatenate([item[2] for item in emitted]),
        pending,
    )


class _BucketWriter:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._handle = open(path, "wb")
        self._parts: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        self._held = 0
        self.total = 0

    def add(self, cell: np.ndarray, offset: np.ndarray, count: np.ndarray, file_id: np.ndarray) -> None:
        if cell.size == 0:
            return
        self._parts.append((cell, offset, count, file_id))
        self._held += int(cell.size)
        if self._held >= 1_000_000:
            self.flush()

    def flush(self) -> None:
        if self._held == 0:
            return
        cell = np.concatenate([part[0] for part in self._parts]).astype(np.uint32, copy=False)
        offset = np.concatenate([part[1] for part in self._parts]).astype(np.uint32, copy=False)
        count = np.concatenate([part[2] for part in self._parts]).astype(np.uint16, copy=False)
        file_id = np.concatenate([part[3] for part in self._parts]).astype(np.uint8, copy=False)
        record = np.empty(cell.shape[0], dtype=BUCKET_DTYPE)
        record["cell"] = cell
        record["offset"] = offset
        record["count"] = count
        record["file_id"] = file_id
        record.tofile(self._handle)
        self.total += int(cell.shape[0])
        self._parts.clear()
        self._held = 0

    def close(self) -> None:
        self.flush()
        self._handle.close()


def _stem(path: str | Path) -> Path:
    path = Path(path)
    name = path.name
    for suffix in (".json", ".cells.npy", ".segs", ".npz"):
        if name.endswith(suffix):
            return path.with_name(name[: -len(suffix)])
    return path


def build_cell_segments(
    snapshot,
    out_path: str | Path,
    cell_size: float = 1.0,
    read_chunk: int = 4_000_000,
    file_start: int = 0,
    file_end: int | None = None,
    n_buckets: int = N_BUCKETS,
) -> None:
    """Read every coordinate once and write the cell-segment index."""
    import h5py

    out = _stem(out_path)
    if file_end is None:
        file_end = snapshot.header.n_files
    box = float(snapshot.header.box_mpc_h)
    nside = int(round(box / cell_size))
    if abs(nside * cell_size - box) > 1.0e-6:
        raise ValueError(f"cell_size {cell_size} does not divide box {box}")
    n_cells = nside ** 3
    hist = np.zeros(n_cells, dtype=np.int64)
    tmp = out.parent / f"{out.name}.build"
    if tmp.exists():
        for child in tmp.glob("bucket_*"):
            child.unlink()
    tmp.mkdir(parents=True, exist_ok=True)
    buckets = [_BucketWriter(tmp / f"bucket_{bucket:03d}.bin") for bucket in range(n_buckets)]
    covered = 0
    n_read = 0

    for file_id in range(file_start, file_end):
        path = snapshot._path(file_id)
        pending: tuple[int, int, int] | None = None
        with h5py.File(path, "r") as handle:
            data = handle["PartType1/Coordinates"]
            npart = int(data.shape[0])
            print(f"cell-seg file {file_id} n={npart}", flush=True)
            n_read += npart
            for start in range(0, npart, read_chunk):
                count = min(read_chunk, npart - start)
                pos = wrap_box(tng_position_to_mpc(data[start:start + count]), box)
                cell = np.floor(pos.astype(np.float64) / cell_size).astype(np.int32)
                np.clip(cell, 0, nside - 1, out=cell)
                cid = _linear_cell(cell, nside)
                cells, offsets, counts, pending = feed_chunk(cid, start, pending)
                if cells.size:
                    _store(buckets, hist, cells, offsets, counts, file_id, n_buckets)
                    covered += int(counts.sum())
            if pending is not None:
                cells = np.asarray([pending[0]], dtype=np.int64)
                offsets = np.asarray([pending[1]], dtype=np.int64)
                counts = np.asarray([pending[2]], dtype=np.int64)
                _store(buckets, hist, cells, offsets, counts, file_id, n_buckets)
                covered += int(pending[2])
                pending = None
        print(f"cell-seg file {file_id} covered={covered}", flush=True)

    for bucket in buckets:
        bucket.close()
    if covered != n_read:
        raise RuntimeError(f"segment coverage {covered} != particles read {n_read}")

    n_segments = int(hist.sum())
    print(f"sorting {n_segments} segments in {n_buckets} buckets", flush=True)
    for bucket in buckets:
        _sort_bucket(bucket.path)

    partial = out.parent / f"{out.name}.partial"
    cells_path = partial.parent / f"{partial.name}.cells.npy"
    segs_path = partial.parent / f"{partial.name}.segs"
    _merge_buckets(buckets, hist, nside, segs_path)
    np.save(cells_path, np.concatenate([np.zeros(1, dtype=np.int64), np.cumsum(hist)]))
    meta = {
        "cell_size_mpc_h": cell_size,
        "nside": nside,
        "box_mpc_h": box,
        "n_cells": n_cells,
        "n_segments": n_segments,
        "n_particles": int(covered),
        "max_count": MAX_COUNT,
        "record": "uint64 little-endian: offset[0:32] count[32:48] file_id[48:56]",
        "snap": snapshot.snap,
        "redshift": snapshot.header.redshift,
        "n_files": snapshot.header.n_files,
        "file_start": file_start,
        "file_end": file_end,
    }
    meta_path = partial.parent / f"{partial.name}.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    for source, dest_name in (
        (meta_path, out.name + ".json"),
        (cells_path, out.name + ".cells.npy"),
        (segs_path, out.name + ".segs"),
    ):
        dest = out.parent / dest_name
        if dest.exists():
            dest.unlink()
        source.rename(dest)
    for bucket in buckets:
        if bucket.path.exists():
            bucket.path.unlink()
    tmp.rmdir()
    print(f"wrote {out}.* segments={n_segments} particles={covered}", flush=True)


def _store(buckets, hist, cells, offsets, counts, file_id: int, n_buckets: int) -> None:
    if counts.size and int(counts.max()) > MAX_COUNT:
        raise RuntimeError("segment count exceeds 16-bit storage")
    hist += np.bincount(cells, minlength=hist.shape[0])
    which = np.asarray(cells % n_buckets, dtype=np.int32)
    order = np.argsort(which, kind="quicksort")
    which = which[order]
    cells = cells[order]
    offsets = offsets[order]
    counts = counts[order]
    file_ids = np.full(cells.shape[0], file_id, dtype=np.uint8)
    cuts = np.flatnonzero(np.diff(which)) + 1
    bounds = np.concatenate([np.zeros(1, dtype=np.int64), cuts, np.asarray([which.size], dtype=np.int64)])
    for index in range(bounds.size - 1):
        start = int(bounds[index])
        end = int(bounds[index + 1])
        buckets[int(which[start])].add(cells[start:end], offsets[start:end], counts[start:end], file_ids[start:end])


def _sort_bucket(path: Path) -> None:
    if path.stat().st_size == 0:
        return
    data = np.fromfile(path, dtype=BUCKET_DTYPE)
    data = data[np.argsort(data["cell"], kind="quicksort")]
    data.tofile(path)
    print(f"sorted {path.name} n={data.shape[0]}", flush=True)


def _merge_buckets(buckets: list[_BucketWriter], hist: np.ndarray, nside: int, segs_path: Path) -> None:
    loaded = []
    cursors = []
    for bucket in buckets:
        if bucket.path.stat().st_size == 0:
            loaded.append(None)
            cursors.append(0)
            continue
        loaded.append(np.memmap(bucket.path, dtype=BUCKET_DTYPE, mode="r"))
        cursors.append(0)
    n_cells = nside ** 3
    expected = np.concatenate([np.zeros(1, dtype=np.int64), np.cumsum(hist)])
    written = 0
    buffer: list[np.ndarray] = []
    buffered = 0
    with open(segs_path, "wb") as handle:
        for cell in range(n_cells):
            if expected[cell] != written:
                raise RuntimeError(f"cell {cell} cursor {written} != {expected[cell]}")
            bucket = cell % len(loaded)
            data = loaded[bucket]
            if data is None:
                continue
            cursor = cursors[bucket]
            if cursor >= data.shape[0] or int(data["cell"][cursor]) != cell:
                continue
            end = cursor + int(hist[cell])
            piece = data[cursor:end]
            if int(piece["cell"][0]) != cell or int(piece["cell"][-1]) != cell:
                raise RuntimeError(f"bucket {bucket} is not grouped by cell {cell}")
            packed = (
                piece["offset"].astype(np.uint64)
                | (piece["count"].astype(np.uint64) << np.uint64(32))
                | (piece["file_id"].astype(np.uint64) << np.uint64(48))
            )
            buffer.append(packed)
            buffered += int(packed.shape[0])
            cursors[bucket] = end
            written += int(packed.shape[0])
            if buffered >= 1_000_000:
                np.concatenate(buffer).tofile(handle)
                buffer.clear()
                buffered = 0
        if buffer:
            np.concatenate(buffer).tofile(handle)
    if written != int(hist.sum()):
        raise RuntimeError(f"wrote {written} segments, histogram has {int(hist.sum())}")
    for bucket, data in enumerate(loaded):
        if data is not None and cursors[bucket] != data.shape[0]:
            raise RuntimeError(f"bucket {bucket} left {data.shape[0] - cursors[bucket]} records")


def merge_ranges(file_id: np.ndarray, offset: np.ndarray, count: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Merge ranges that touch or overlap in the same file."""
    if file_id.size == 0:
        return file_id, offset, count
    order = np.lexsort((offset, file_id))
    file_id = np.asarray(file_id, dtype=np.int64)[order]
    offset = np.asarray(offset, dtype=np.int64)[order]
    count = np.asarray(count, dtype=np.int64)[order]
    out_file = [int(file_id[0])]
    out_offset = [int(offset[0])]
    out_count = [int(count[0])]
    for index in range(1, file_id.shape[0]):
        fid = int(file_id[index])
        start = int(offset[index])
        length = int(count[index])
        if fid == out_file[-1] and start <= out_offset[-1] + out_count[-1]:
            end = max(out_offset[-1] + out_count[-1], start + length)
            out_count[-1] = end - out_offset[-1]
        else:
            out_file.append(fid)
            out_offset.append(start)
            out_count.append(length)
    return (
        np.asarray(out_file, dtype=np.int32),
        np.asarray(out_offset, dtype=np.int64),
        np.asarray(out_count, dtype=np.int64),
    )


class CellSegmentIndex:
    def __init__(self, path: str | Path):
        stem = _stem(path)
        self.stem = stem
        self.meta = json.loads((stem.parent / f"{stem.name}.json").read_text())
        self.cells = np.load(stem.parent / f"{stem.name}.cells.npy")
        n_segments = int(self.cells[-1])
        self.segs = np.memmap(
            stem.parent / f"{stem.name}.segs",
            dtype="<u8",
            mode="r",
            shape=(n_segments,),
        )

    def ranges_for_sphere(self, center: np.ndarray, radius: float, box: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """File ranges whose cells meet the sphere, before the exact radius cut.

        The radius is expanded by the same pad as ``_sphere_mask`` so a particle
        the mask keeps cannot sit in a cell we skipped.
        """
        reach = float(radius) * 1.0001 + 1.0e-3
        cell_ids = cell_ids_for_sphere(
            center,
            reach,
            box,
            float(self.meta["cell_size_mpc_h"]),
            int(self.meta["nside"]),
        )
        if cell_ids.size == 0:
            return (
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.int64),
            )
        parts = []
        for cell in cell_ids.tolist():
            start = int(self.cells[cell])
            end = int(self.cells[cell + 1])
            if end > start:
                parts.append(self.segs[start:end])
        if not parts:
            return (
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.int64),
            )
        packed = np.concatenate(parts)
        offset = (packed & np.uint64(0xFFFFFFFF)).astype(np.int64)
        count = ((packed >> np.uint64(32)) & np.uint64(0xFFFF)).astype(np.int64)
        file_id = ((packed >> np.uint64(48)) & np.uint64(0xFF)).astype(np.int32)
        return merge_ranges(file_id, offset, count)
