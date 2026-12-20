"""IllustrisTNG / Arepo HDF5 snapshot reader."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

from haloprop.io.base import SnapshotHeader, tng_position_to_mpc, wrap_box
from haloprop.io.cellseg import CellSegmentIndex
from haloprop.io.spatial import BlockIndex


class TNGSnapshot:
    def __init__(self, base_dir: str | Path, snap: int = 99):
        self.base_dir = Path(base_dir)
        self.snap = int(snap)
        self.snapdir = self.base_dir / "output" / f"snapdir_{self.snap:03d}"
        if not self.snapdir.is_dir():
            raise FileNotFoundError(self.snapdir)
        self.header = self._read_header()
        self.index: BlockIndex | None = None
        self.cell_index: CellSegmentIndex | None = None

    def _path(self, file_id: int) -> Path:
        return self.snapdir / f"snap_{self.snap:03d}.{file_id}.hdf5"

    def _read_header(self) -> SnapshotHeader:
        with h5py.File(self._path(0), "r") as handle:
            attrs = handle["Header"].attrs
            mass_1e10 = float(attrs["MassTable"][1])
            n_low = int(attrs["NumPart_Total"][1])
            n_high = int(attrs["NumPart_Total_HighWord"][1]) if "NumPart_Total_HighWord" in attrs else 0
            return SnapshotHeader(
                box_mpc_h=float(attrs["BoxSize"]) / 1000.0,
                redshift=float(attrs["Redshift"]),
                omega_m=float(attrs["Omega0"]),
                omega_lambda=float(attrs["OmegaLambda"]),
                hubble=float(attrs["HubbleParam"]),
                particle_mass_msun_h=mass_1e10 * 1.0e10,
                n_files=int(attrs["NumFilesPerSnapshot"]),
                n_particles=n_low + n_high * 2**32,
            )

    def particle_count(self, file_id: int) -> int:
        with h5py.File(self._path(file_id), "r") as handle:
            return int(handle["Header"].attrs["NumPart_ThisFile"][1])

    def read_positions(self, file_id: int, offset: int, count: int) -> np.ndarray:
        with h5py.File(self._path(file_id), "r") as handle:
            raw = handle["PartType1/Coordinates"][offset:offset + count]
        pos = tng_position_to_mpc(raw)
        return wrap_box(pos, self.header.box_mpc_h)

    def read_velocities(self, file_id: int, offset: int, count: int) -> np.ndarray:
        with h5py.File(self._path(file_id), "r") as handle:
            vel = handle["PartType1/Velocities"][offset:offset + count]
        return np.asarray(vel, dtype=np.float32)

    def attach_index(self, path: str | Path) -> None:
        self.index = BlockIndex(path)

    def attach_cell_index(self, path: str | Path) -> None:
        self.cell_index = CellSegmentIndex(path)

    def query_sphere(self, center: np.ndarray, radius: float, velocities: bool = True) -> dict[str, np.ndarray]:
        """Particles in a periodic sphere.

        ``radius`` is comoving Mpc/h. A cell-segment index reads only the grid
        cells the sphere touches. A block index reads overlapping 65536-particle
        blocks. Without either index the scan covers every file and is a batch job.
        ``velocities=False`` skips the velocity arrays. Concentration and the
        large-scale shells do not use them.
        """
        if self.cell_index is not None:
            return self._query_cell_index(center, radius, velocities)
        if self.index is None:
            return self._query_scan(center, radius, velocities)
        return self._query_index(center, radius, velocities)

    def _query_cell_index(self, center: np.ndarray, radius: float, velocities: bool = True) -> dict[str, np.ndarray]:
        assert self.cell_index is not None
        file_id, offset, count = self.cell_index.ranges_for_sphere(center, radius, self.header.box_mpc_h)
        n_particles = int(count.sum()) if count.size else 0
        print(
            f"query cells segments {file_id.size} particles {n_particles}",
            flush=True,
        )
        return self._read_ranges(file_id, offset, count, center, radius, velocities)

    def _read_ranges(self, file_id, offset, count, center, radius, velocities: bool = True) -> dict[str, np.ndarray]:
        pos_parts = []
        vel_parts = []
        file_parts = []
        row_parts = []
        current_file = None
        handle = None
        try:
            for index in range(int(file_id.shape[0])):
                fid = int(file_id[index])
                start = int(offset[index])
                length = int(count[index])
                if fid != current_file:
                    if handle is not None:
                        handle.close()
                    handle = h5py.File(self._path(fid), "r")
                    current_file = fid
                raw = handle["PartType1/Coordinates"][start:start + length]
                pos = wrap_box(tng_position_to_mpc(raw), self.header.box_mpc_h)
                mask = _sphere_mask(pos, center, radius, self.header.box_mpc_h)
                if not np.any(mask):
                    continue
                pos_parts.append(pos[mask])
                if velocities:
                    vel = np.asarray(handle["PartType1/Velocities"][start:start + length], dtype=np.float32)
                    vel_parts.append(vel[mask])
                file_parts.append(np.full(int(mask.sum()), fid, dtype=np.int32))
                row_parts.append(np.arange(start, start + length, dtype=np.int64)[mask])
        finally:
            if handle is not None:
                handle.close()
        if not pos_parts:
            return _empty_sample(velocities)
        sample = {
            "pos": np.concatenate(pos_parts),
            "file_id": np.concatenate(file_parts),
            "row": np.concatenate(row_parts),
        }
        if velocities:
            sample["vel"] = np.concatenate(vel_parts)
        return sample

    def _query_index(self, center: np.ndarray, radius: float, velocities: bool = True) -> dict[str, np.ndarray]:
        assert self.index is not None
        hits = self.index.blocks_for_sphere(center, radius, self.header.box_mpc_h)
        print(f"query blocks {hits.size} / {self.index.file_id.size}", flush=True)
        return self._read_blocks(hits, center, radius, velocities)

    def _read_blocks(self, hits: np.ndarray, center: np.ndarray, radius: float, velocities: bool = True) -> dict[str, np.ndarray]:
        assert self.index is not None
        order = hits[np.argsort(self.index.file_id[hits] * 10**12 + self.index.offset[hits])]
        pos_parts = []
        vel_parts = []
        file_parts = []
        row_parts = []
        index = self.index
        current_file = None
        handle = None
        try:
            for block_id in order:
                file_id = int(index.file_id[block_id])
                offset = int(index.offset[block_id])
                count = int(index.count[block_id])
                if file_id != current_file:
                    if handle is not None:
                        handle.close()
                    handle = h5py.File(self._path(file_id), "r")
                    current_file = file_id
                raw = handle["PartType1/Coordinates"][offset:offset + count]
                pos = wrap_box(tng_position_to_mpc(raw), self.header.box_mpc_h)
                mask = _sphere_mask(pos, center, radius, self.header.box_mpc_h)
                if not np.any(mask):
                    continue
                pos_parts.append(pos[mask])
                if velocities:
                    vel = np.asarray(handle["PartType1/Velocities"][offset:offset + count], dtype=np.float32)
                    vel_parts.append(vel[mask])
                file_parts.append(np.full(int(mask.sum()), file_id, dtype=np.int32))
                rows = np.arange(offset, offset + count, dtype=np.int64)[mask]
                row_parts.append(rows)
        finally:
            if handle is not None:
                handle.close()
        if not pos_parts:
            return _empty_sample(velocities)
        sample = {
            "pos": np.concatenate(pos_parts),
            "file_id": np.concatenate(file_parts),
            "row": np.concatenate(row_parts),
        }
        if velocities:
            sample["vel"] = np.concatenate(vel_parts)
        return sample

    def _query_scan(self, center: np.ndarray, radius: float, velocities: bool = True) -> dict[str, np.ndarray]:
        pos_parts = []
        vel_parts = []
        file_parts = []
        row_parts = []
        chunk = 4_000_000
        for file_id in range(self.header.n_files):
            npart = self.particle_count(file_id)
            print(f"scan file {file_id} n={npart}", flush=True)
            for offset in range(0, npart, chunk):
                count = min(chunk, npart - offset)
                pos = self.read_positions(file_id, offset, count)
                mask = _sphere_mask(pos, center, radius, self.header.box_mpc_h)
                if not np.any(mask):
                    continue
                pos_parts.append(pos[mask])
                if velocities:
                    vel = self.read_velocities(file_id, offset, count)
                    vel_parts.append(vel[mask])
                file_parts.append(np.full(int(mask.sum()), file_id, dtype=np.int32))
                row_parts.append(np.arange(offset, offset + count, dtype=np.int64)[mask])
        if not pos_parts:
            return _empty_sample(velocities)
        sample = {
            "pos": np.concatenate(pos_parts),
            "file_id": np.concatenate(file_parts),
            "row": np.concatenate(row_parts),
        }
        if velocities:
            sample["vel"] = np.concatenate(vel_parts)
        return sample


def _sphere_mask(pos: np.ndarray, center: np.ndarray, radius: float, box: float) -> np.ndarray:
    """Generous comoving prefilter. The C++ kernel applies the exact Rvir cut."""
    delta = pos.astype(np.float64) - np.asarray(center, dtype=np.float64)
    delta -= box * np.round(delta / box)
    return np.einsum("ij,ij->i", delta, delta) <= (radius * 1.0001 + 1.0e-3) ** 2


def _empty_sample(velocities: bool = True) -> dict[str, np.ndarray]:
    sample = {
        "pos": np.zeros((0, 3), np.float32),
        "file_id": np.zeros(0, np.int32),
        "row": np.zeros(0, np.int64),
    }
    if velocities:
        sample["vel"] = np.zeros((0, 3), np.float32)
    return sample
