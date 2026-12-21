"""Dark-matter halo properties and the large-scale density around them.

Each quantity has its own function. Calling one does not compute the others.
"""

from cospart.catalog import Halo, read_catalog
from cospart.cosmology import hubble_scaling, rvir_from_mvir
from cospart.io.tng import TNGSnapshot
from cospart.params import Params, load_params, open_snapshot
from cospart.properties.environment import Overdensity, PairCounts, compute_overdensity, compute_pair_counts
from cospart.properties.halo_prop import (
    Concentration,
    HaloBeta,
    HaloShape,
    SpinProfile,
    UnboundCount,
    compute_beta,
    compute_concentration,
    compute_shape,
    compute_spin_profile,
    compute_unbound,
)
from cospart.properties.from_sample import (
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
