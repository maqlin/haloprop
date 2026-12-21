"""Colibre snapshot reader.

Implement the same three operations as ``TNGSnapshot``:

* ``header`` with box, redshift, Omega_m and particle mass
* ``read_positions(file_id, offset, count)`` -> float32 comoving Mpc/h
* ``read_velocities(file_id, offset, count)`` -> float32 internal velocities

``BlockIndex.build`` and ``compute_spin_profile`` then work unchanged.
"""

from __future__ import annotations


class ColibreSnapshot:
    def __init__(self, base_dir: str, snap: int):
        raise NotImplementedError(
            "Colibre I/O is not implemented. Add a reader with the TNGSnapshot methods; "
            f"requested path={base_dir} snap={snap}."
        )
