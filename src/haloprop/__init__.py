"""Fast dark-matter halo properties."""

from haloprop.catalog import Halo, read_catalog
from haloprop.cosmology import hubble_scaling, rvir_from_mvir
from haloprop.io.tng import TNGSnapshot
from haloprop.properties.spin import SpinProfile, compute_spin_profile

__all__ = [
    "Halo",
    "read_catalog",
    "hubble_scaling",
    "rvir_from_mvir",
    "TNGSnapshot",
    "SpinProfile",
    "compute_spin_profile",
]
