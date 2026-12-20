"""Block bounding-box index for sphere queries.

Raw TNG files are not one-file-per-region: each of the 75 HDF5 chunks spans
most of the 205 Mpc/h box, so a file-level bounding box cannot skip I/O.
Inside a file, Arepo writes particles in spatial order. A contiguous block
of 65536 particles is usually only a few Mpc/h across.

The index stores one axis-aligned box per block. A query reads only the
blocks whose box meets the search sphere under periodic boundaries. This is
the same idea as ``mpi_split_TNG300_particle.cpp`` (assign particles to
spatial tiles once, then touch only the tiles a halo needs) without
rewriting the particle data.

Building the index reads every coordinate once. That is the heavy job.
After it exists, one halo is a few gigabytes of reads instead of the full
snapshot.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class BlockRecord:
    file_id: np.ndarray
    offset: np.ndarray
    count: np.ndarray
    bmin: np.ndarray
    bmax: np.ndarray


def period_delta(a: np.ndarray, b: np.ndarray, box: float) -> np.ndarray:
    """Shortest signed separation, matching ``period_box_dd`` tie breaks."""
    delta = a - b
    plus = delta + box
    minus = delta - box
    out = delta
    out = np.where(np.abs(plus) < np.abs(out), plus, out)
    out = np.where(np.abs(minus) < np.abs(out), minus, out)
    return out


def aabb_overlaps_sphere(center: np.ndarray, radius: float, bmin: np.ndarray, bmax: np.ndarray, box: float) -> np.ndarray:
    """Periodic point-to-box test used by ``judge_cell_in``."""
    center = np.asarray(center, dtype=np.float64)
    distance2 = np.zeros(bmin.shape[0], dtype=np.float64)
    for dim in range(3):
        c = center[dim]
        lo = bmin[:, dim]
        hi = bmax[:, dim]
        inside = (c >= lo) & (c <= hi)
        d_hi = np.abs(period_delta(c, hi, box))
        d_lo = np.abs(period_delta(c, lo, box))
        dist = np.minimum(d_hi, d_lo)
        dist = np.where(inside, 0.0, dist)
        distance2 += dist * dist
    return distance2 <= radius * radius


class BlockIndex:
    def __init__(self, path: str | Path):
        path = Path(path)
        data = np.load(path)
        self.path = path
        self.file_id = data["file_id"]
        self.offset = data["offset"]
        self.count = data["count"]
        self.bmin = data["bmin"]
        self.bmax = data["bmax"]
        meta_path = path.with_suffix(".json")
        self.meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}

    @staticmethod
    def build(
        snapshot,
        out_path: str | Path,
        block_size: int = 65536,
        read_chunk: int = 4_000_000,
        file_start: int = 0,
        file_end: int | None = None,
    ) -> None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if file_end is None:
            file_end = snapshot.header.n_files
        files: list[int] = []
        offsets: list[int] = []
        counts: list[int] = []
        bmins: list[np.ndarray] = []
        bmaxs: list[np.ndarray] = []

        for file_id in range(file_start, file_end):
            npart = snapshot.particle_count(file_id)
            print(f"index file {file_id} n={npart}", flush=True)
            if npart == 0:
                continue
            for start in range(0, npart, read_chunk):
                count = min(read_chunk, npart - start)
                pos = snapshot.read_positions(file_id, start, count)
                for block_start in range(0, count, block_size):
                    block = pos[block_start:block_start + block_size]
                    files.append(file_id)
                    offsets.append(start + block_start)
                    counts.append(int(block.shape[0]))
                    bmins.append(block.min(axis=0))
                    bmaxs.append(block.max(axis=0))

        # Only the arrays a sphere query reads. No 960-file partition bounds.
        np.savez(
            out_path,
            file_id=np.asarray(files, dtype=np.int32),
            offset=np.asarray(offsets, dtype=np.int64),
            count=np.asarray(counts, dtype=np.int32),
            bmin=np.vstack(bmins) if bmins else np.zeros((0, 3), np.float32),
            bmax=np.vstack(bmaxs) if bmaxs else np.zeros((0, 3), np.float32),
        )
        meta = {
            "block_size": block_size,
            "box_mpc_h": snapshot.header.box_mpc_h,
            "redshift": snapshot.header.redshift,
            "omega_m": snapshot.header.omega_m,
            "n_files": snapshot.header.n_files,
            "file_start": file_start,
            "file_end": file_end,
            "snap": snapshot.snap,
        }
        out_path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
        print(f"wrote {out_path} blocks={len(files)}", flush=True)

    def blocks_for_sphere(self, center: np.ndarray, radius: float, box: float, pad: float = 1.0e-2) -> np.ndarray:
        return np.flatnonzero(aabb_overlaps_sphere(center, radius + pad, self.bmin, self.bmax, box))


def merge_indexes(parts: list[str | Path], out_path: str | Path) -> None:
    """Combine index pieces from separate file ranges."""
    out_path = Path(out_path)
    loaded = [BlockIndex(path) for path in parts]
    np.savez(
        out_path,
        file_id=np.concatenate([item.file_id for item in loaded]),
        offset=np.concatenate([item.offset for item in loaded]),
        count=np.concatenate([item.count for item in loaded]),
        bmin=np.vstack([item.bmin for item in loaded]),
        bmax=np.vstack([item.bmax for item in loaded]),
    )
    meta = dict(loaded[0].meta)
    meta["file_start"] = min(item.meta.get("file_start", 0) for item in loaded)
    meta["file_end"] = max(item.meta.get("file_end", 0) for item in loaded)
    out_path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
