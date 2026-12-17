"""Compare the first HDF5 particles with the gadget export they were written into."""

import numpy as np

from haloprop.io.tng import TNGSnapshot


def test_first_particles_match_gadget_file30():
    import struct
    snap = TNGSnapshot("/hscratch/maqlin/TNG300-1-Dark", 99)
    pos = snap.read_positions(0, 0, 5)
    path = "/sscratch/maqlin/TNG300-1-Dark/snap_099/TNG300_ODM_snapshot_099.30"
    with open(path, "rb") as handle:
        handle.seek(4 + 256 + 4 + 4)
        gadget = np.array([struct.unpack("3f", handle.read(12)) for _ in range(5)], dtype=np.float32)
    assert pos.shape == (5, 3)
    assert pos.tobytes() == gadget.tobytes()
