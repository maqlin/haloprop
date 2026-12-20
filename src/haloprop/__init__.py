"""Dark-matter halo properties and the large-scale density around them.

Each quantity has its own function. Calling one does not compute the others.
"""

from haloprop.catalog import Halo, read_catalog
from haloprop.cosmology import hubble_scaling, rvir_from_mvir
from haloprop.io.tng import TNGSnapshot
from haloprop.params import Params, load_params, open_snapshot
from haloprop.properties.beta import HaloBeta, compute_beta
from haloprop.properties.concentration import Concentration, compute_concentration
from haloprop.properties.environment import Overdensity, PairCounts, compute_overdensity, compute_pair_counts
from haloprop.properties.shape import HaloShape, compute_shape
from haloprop.properties.spin import SpinProfile, compute_spin_profile
from haloprop.properties.unbound import UnboundCount, compute_unbound
from haloprop.properties.from_sample import (
    beta_from_sample,
    concentration_from_sample,
    overdensity_from_sample,
    pair_counts_from_sample,
    properties_from_sample,
    shape_from_sample,
    spin_profile_from_sample,
    unbound_from_sample,
)

__all__ = [
    "Halo",
    "read_catalog",
    "hubble_scaling",
    "rvir_from_mvir",
    "TNGSnapshot",
    "Params",
    "load_params",
    "open_snapshot",
    "SpinProfile",
    "compute_spin_profile",
    "UnboundCount",
    "compute_unbound",
    "Concentration",
    "compute_concentration",
    "HaloShape",
    "compute_shape",
    "HaloBeta",
    "compute_beta",
    "PairCounts",
    "compute_pair_counts",
    "Overdensity",
    "compute_overdensity",
    "spin_profile_from_sample",
    "shape_from_sample",
    "beta_from_sample",
    "unbound_from_sample",
    "concentration_from_sample",
    "pair_counts_from_sample",
    "overdensity_from_sample",
    "properties_from_sample",
]
