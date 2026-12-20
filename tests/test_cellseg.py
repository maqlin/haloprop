"""Segment chopping covers every particle once, including across chunk edges."""

import numpy as np

from haloprop.io.cellseg import cell_ids_for_sphere, feed_chunk


def _cover(chunks, max_count=65535):
    pending = None
    segments = []
    offset = 0
    for cid in chunks:
        cells, starts, counts, pending = feed_chunk(np.asarray(cid), offset, pending, max_count=max_count)
        for cell, start, count in zip(cells.tolist(), starts.tolist(), counts.tolist()):
            segments.append((cell, start, count))
        offset += len(cid)
    if pending is not None:
        segments.append(pending)
    return segments


def _assert_tiled(cid, segments):
    covered = np.full(len(cid), -1, dtype=np.int64)
    for cell, start, count in segments:
        assert count > 0
        assert np.all(covered[start:start + count] == -1)
        assert np.all(cid[start:start + count] == cell)
        covered[start:start + count] = cell
    assert np.all(covered == cid)


def test_runs_tile_random_chunks():
    rng = np.random.default_rng(7)
    cid = rng.integers(0, 50, size=20000)
    chunks = np.array_split(cid, 7)
    _assert_tiled(cid, _cover(chunks, max_count=100))


def test_same_cell_merges_across_chunks():
    cid = np.zeros(1000, dtype=np.int64)
    segments = _cover(np.array_split(cid, 4), max_count=65535)
    assert segments == [(0, 0, 1000)]


def test_long_run_splits_at_max_count():
    cid = np.full(130, 3, dtype=np.int64)
    segments = _cover([cid], max_count=50)
    assert [item[2] for item in segments] == [50, 50, 30]
    assert [item[1] for item in segments] == [0, 50, 100]
    _assert_tiled(cid, segments)


def test_sphere_wraps_to_the_far_cell():
    cells = cell_ids_for_sphere(np.array([0.02, 10.5, 20.5]), 0.05, 205.0, 1.0, 205)
    base = 205 * (10 + 205 * 20)
    assert 0 + base in cells
    assert 204 + base in cells
