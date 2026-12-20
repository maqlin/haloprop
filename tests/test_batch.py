"""Batch tile reads on an in-memory cell grid. Does not open a snapshot."""

import numpy as np

from haloprop.catalog import Halo
from haloprop.io.batch import (
    COMPLETE,
    BatchReadStats,
    _BlockGate,
    _coalesce_segments,
    _decode_segments,
    _kept_groups,
    iter_covered_halos,
)


def _cell(pos, rows, cell):
    pos = np.asarray(pos, dtype=np.float32)
    rows = np.asarray(rows, dtype=np.int64)
    vel = np.zeros((rows.shape[0], 3), dtype=np.float32)
    vel[:, 0] = rows.astype(np.float32)
    return {
        "pos": pos,
        "vel": vel,
        "file_id": np.full(rows.shape[0], int(cell), dtype=np.int32),
        "row": rows,
    }


class _Grid:
    """Four cells on a side. ``read_cells`` records each request once."""

    def __init__(self, cells):
        self.box_mpc_h = 4.0
        self.nside = 4
        self.cell_size_mpc_h = 1.0
        self._cells = cells
        self.calls = []

    def read_cells(self, cell_ids, velocities):
        ids = [int(cell) for cell in cell_ids]
        self.calls.append(ids)
        out = {}
        for cell in ids:
            if cell in self._cells:
                out[cell] = self._cells[cell]
        return out


def _world():
    # Box 4, tiles of 2. Cell id = x + 4 * (y + 4 * z).
    # inside    (0.5, 0.5, 0.5) r=0.25   -> cell 0, finishes on tile 0
    # straddler (2.0, 0.5, 0.5) r=0.375  -> cells 1 and 2, two tiles
    # periodic  (0.125, 0.5, 0.5) r=0.25 -> cells 0 and 3 (wrap)
    # empty     (0.5, 2.5, 0.5) r=0.25   -> cell 8, no particles
    cells = {
        0: _cell(
            [[0.5, 0.5, 0.5], [0.875, 0.5, 0.5], [0.125, 0.5, 0.5]],
            [10, 11, 12],
            0,
        ),
        1: _cell([[1.75, 0.5, 0.5], [1.25, 0.5, 0.5]], [20, 21], 1),
        2: _cell([[2.25, 0.5, 0.5], [2.75, 0.5, 0.5]], [22, 23], 2),
        3: _cell([[3.875, 0.5, 0.5], [3.5, 0.5, 0.5]], [30, 31], 3),
    }
    grid = _Grid(cells)
    halos = [
        Halo(1, 1, 0.5, 0.5, 0.5, 0, 0, 0),
        Halo(2, 1, 2.0, 0.5, 0.5, 0, 0, 0),
        Halo(3, 1, 0.125, 0.5, 0.5, 0, 0, 0),
        Halo(4, 1, 0.5, 2.5, 0.5, 0, 0, 0),
    ]
    radii = {1.0: 0.25, 2.0: 0.375, 3.0: 0.25, 4.0: 0.25}

    def radius_for_halo(halo):
        return radii[halo.id]

    return grid, halos, radius_for_halo


def test_covered_halo_yields_before_tiles_finish_the_straddler():
    grid, halos, radius_for_halo = _world()
    found = iter_covered_halos(grid, halos, radius_for_halo, velocities=True, tile_cells=2)

    halo, sample, status = next(found)
    assert halo.id == 1
    assert status == COMPLETE
    assert grid.calls == [[0, 1]]
    _assert_rows(sample, [10], [[0.5, 0.5, 0.5]])
    assert sample["vel"].dtype == np.float32
    np.testing.assert_array_equal(sample["vel"][:, 0], sample["row"].astype(np.float32))

    halo, sample, status = next(found)
    assert halo.id == 2
    assert status == COMPLETE
    assert grid.calls == [[0, 1], [2, 3]]
    _assert_rows(sample, [20, 22], [[1.75, 0.5, 0.5], [2.25, 0.5, 0.5]])
    np.testing.assert_array_equal(sample["file_id"], np.array([1, 2], dtype=np.int32))
    assert len(sample["row"]) == len(set(sample["row"].tolist()))

    halo, sample, status = next(found)
    assert halo.id == 3
    assert status == COMPLETE
    assert grid.calls == [[0, 1], [2, 3]]
    _assert_rows(sample, [12, 30], [[0.125, 0.5, 0.5], [3.875, 0.5, 0.5]])
    assert len(sample["row"]) == len(set(sample["row"].tolist()))

    halo, sample, status = next(found)
    assert halo.id == 4
    assert status == COMPLETE
    assert grid.calls == [[0, 1], [2, 3], [8]]
    assert sample["pos"].shape == (0, 3)
    assert sample["pos"].dtype == np.float32
    assert sample["vel"].shape == (0, 3)
    assert sample["file_id"].shape == (0,)
    assert sample["row"].shape == (0,)
    assert sample["row"].dtype == np.int64

    drained = False
    try:
        next(found)
    except StopIteration:
        drained = True
    assert drained
    flat = [cell for call in grid.calls for cell in call]
    assert len(flat) == len(set(flat))
    assert flat.count(0) == 1
    assert flat.count(1) == 1
    assert flat.count(2) == 1


def test_velocities_can_be_omitted():
    grid, halos, radius_for_halo = _world()
    results = list(
        iter_covered_halos(grid, halos, radius_for_halo, velocities=False, tile_cells=2)
    )
    assert [halo.id for halo, _sample, status in results] == [1, 2, 3, 4]
    assert [status for _halo, _sample, status in results] == [COMPLETE] * 4
    for _halo, sample, _status in results:
        assert "vel" not in sample
        assert sample["pos"].dtype == np.float32
    _assert_rows(results[1][1], [20, 22], [[1.75, 0.5, 0.5], [2.25, 0.5, 0.5]])


def test_one_radius_applies_to_every_halo():
    cells = {
        0: _cell([[0.5, 0.5, 0.5], [0.25, 0.5, 0.5]], [1, 2], 0),
    }
    grid = _Grid(cells)
    halos = [
        Halo(1, 1, 0.5, 0.5, 0.5, 0, 0, 0),
        Halo(2, 1, 0.25, 0.5, 0.5, 0, 0, 0),
    ]
    results = list(iter_covered_halos(grid, halos, 0.2, velocities=False, tile_cells=2))
    assert [halo.id for halo, _sample, _status in results] == [1, 2]
    assert grid.calls == [[0]]
    _assert_rows(results[0][1], [1], [[0.5, 0.5, 0.5]])
    _assert_rows(results[1][1], [2], [[0.25, 0.5, 0.5]])


def test_snapshot_without_cell_index_raises():
    class _Snap:
        cell_index = None

    raised = False
    try:
        iter_covered_halos(_Snap(), [], 1.0)
    except RuntimeError:
        raised = True
    assert raised


def test_segment_decode_skips_empty_cells_and_coalesces_touching_ranges():
    """On-disk records are offset | count<<32 | file_id<<48. No HDF5."""

    def pack(offset, count, file_id):
        return (
            np.uint64(offset)
            | (np.uint64(count) << np.uint64(32))
            | (np.uint64(file_id) << np.uint64(48))
        )

    class _Index:
        cells = np.array([0, 0, 4], dtype=np.int64)
        segs = np.array(
            [pack(100, 10, 2), pack(110, 5, 2), pack(200, 4, 2), pack(50, 3, 1)],
            dtype="<u8",
        )

    assert _decode_segments(_Index(), [0]) is None
    groups = _coalesce_segments(*_decode_segments(_Index(), [0, 1]))
    assert [(item[0], item[1], item[2]) for item in groups] == [
        (1, 50, 3),
        (2, 100, 15),
        (2, 200, 4),
    ]
    assert groups[1][3] == [(1, 100, 10), (1, 110, 5)]


def test_radius_sequence_must_match_halos():
    grid = _Grid({})
    halo = Halo(1, 1, 0.5, 0.5, 0.5, 0, 0, 0)
    raised = False
    try:
        iter_covered_halos(grid, [halo, halo], [0.1], tile_cells=2)
    except ValueError:
        raised = True
    assert raised


def test_far_file_is_not_passed_to_the_reader():
    """A block far from both halos never reaches the reader. No snapshot is opened."""
    centers = np.array([[0.3, 10.0, 10.0], [0.8, 10.4, 9.7]], dtype=np.float64)
    radii = np.array([1.0, 0.6])
    # File 2 sits on the halos, file 5 wraps onto them, file 8 is far from both.

    class _Blocks:
        file_id = np.array([2, 5, 8], dtype=np.int32)
        offset = np.array([0, 0, 100], dtype=np.int64)
        count = np.array([40, 40, 30], dtype=np.int32)
        bmin = np.array([[0.0, 9.0, 9.0], [204.2, 9.5, 9.5], [80.0, 80.0, 80.0]])
        bmax = np.array([[1.5, 11.0, 11.0], [204.8, 11.0, 11.0], [81.0, 82.0, 83.0]])

    gate = _BlockGate(_Blocks(), centers, radii, 205.0)
    stats = BatchReadStats()
    groups = _kept_groups(
        np.array([4, 5, 6], dtype=np.int64),
        np.array([2, 5, 8], dtype=np.int32),
        np.array([0, 0, 100], dtype=np.int64),
        np.array([10, 8, 12], dtype=np.int64),
        gate,
        stats,
    )
    opened = []

    def reader(fid, start, length, _pieces):
        opened.append((int(fid), int(start), int(length)))

    for group in groups:
        reader(*group)

    assert opened == [(2, 0, 10), (5, 0, 8)]
    assert all(item[0] != 8 for item in opened)
    assert stats.files_skipped == 1
    assert stats.segments_skipped == 1
    assert stats.files_far_in_index == 1
    assert 8 in stats.files_skipped_ids


def _assert_rows(sample, rows, pos):
    np.testing.assert_array_equal(sample["row"], np.asarray(rows, dtype=np.int64))
    np.testing.assert_array_equal(sample["pos"], np.asarray(pos, dtype=np.float32))
    assert sample["pos"].dtype == np.float32
    assert sample["file_id"].dtype == np.int32
    assert sample["file_id"].shape == (len(rows),)
    assert sample["pos"].shape == (len(rows), 3)
