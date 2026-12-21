#!/usr/bin/env python3
"""After the cell-segment index exists, time a 1 Rvir read and compare beta.

The reference file is the last column of
``TNG300_snap099_M10.5_M_cvmax_abclenA3_beta.txt`` (M, cvmax, a, b, c, Ax, Ay, Az, beta).
Beta is computed from particles inside 1 Rvir, once with every particle and once
with the bound subset of that same sample.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from cospart.catalog import read_catalog
from cospart.cosmology import rvir_from_mvir
from cospart.io.tng import TNGSnapshot
from cospart.properties.halo_prop import compute_beta


def _last_reference(path: Path) -> tuple[float, float]:
    last = ""
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip() and not line.startswith("#"):
                last = line
    cols = last.split()
    if len(cols) < 2:
        raise RuntimeError(f"reference line is too short: {last!r}")
    return float(cols[0]), float(cols[-1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="/hscratch/maqlin/TNG300-1-Dark")
    parser.add_argument("--snap", type=int, default=99)
    parser.add_argument("--index", required=True)
    parser.add_argument(
        "--catalog",
        default="/sscratch/maqlin/TNG300-1-Dark/Spin_profile/diffz/TNG300_IdMxyzvs_M10.5_Group.snap99.txt",
    )
    parser.add_argument(
        "--reference",
        default="/sscratch/maqlin/TNG300-1-Dark/Spin_profile/diffz/TNG300_snap099_M10.5_M_cvmax_abclenA3_beta.txt",
    )
    parser.add_argument(
        "--out",
        default="/sscratch/maqlin/TNG300-1-Dark/haloprop_cache/snap099_cell_segments.bench.txt",
    )
    args = parser.parse_args()
    snapshot = TNGSnapshot(args.base, args.snap)
    snapshot.attach_cell_index(args.index)
    halo = read_catalog(args.catalog)[-1]
    ref_mvir, ref_beta = _last_reference(Path(args.reference))
    rvir = rvir_from_mvir(snapshot.header.redshift, snapshot.header.omega_m, halo.mvir * 1.0e10)
    started = time.perf_counter()
    beta_all = compute_beta(snapshot, halo, rmax=1.0, particles_mode="all")
    seconds_all = time.perf_counter() - started
    started = time.perf_counter()
    beta_bound = compute_beta(snapshot, halo, rmax=1.0, particles_mode="bound")
    seconds_bound = time.perf_counter() - started
    diff_all = beta_all.beta - ref_beta
    diff_bound = beta_bound.beta - ref_beta
    lines = [
        f"halo_mvir_1e10 {halo.mvir}",
        f"reference_mvir_1e10 {ref_mvir}",
        f"rvir_mpc_h {rvir}",
        f"reference_beta {ref_beta:.8f}",
        f"beta_all {beta_all.beta:.8f}",
        f"n_all {beta_all.n_selected}",
        f"seconds_all {seconds_all:.3f}",
        f"abs_diff_all {abs(diff_all):.8e}",
        f"match_all {'yes' if abs(diff_all) < 1.0e-4 else 'no'}",
        f"beta_bound {beta_bound.beta:.8f}",
        f"n_bound_sample {beta_bound.n_selected}",
        f"seconds_bound {seconds_bound:.3f}",
        f"abs_diff_bound {abs(diff_bound):.8e}",
        f"match_bound {'yes' if abs(diff_bound) < 1.0e-4 else 'no'}",
    ]
    text = "\n".join(lines) + "\n"
    print(text, end="", flush=True)
    Path(args.out).write_text(text)


if __name__ == "__main__":
    main()
