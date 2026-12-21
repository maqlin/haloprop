#!/usr/bin/env python3
"""Compute the 0-4 Rvir spin profile of one catalog halo.

The printed comparison is against the old text file. That file followed
the 960-file particle order, which this package no longer applies, so the
lines are not expected to match character for character.
"""

from __future__ import annotations

import argparse

from cospart.catalog import read_catalog
from cospart.io.tng import TNGSnapshot
from cospart.properties.halo_prop import compute_spin_profile


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="/hscratch/maqlin/TNG300-1-Dark")
    parser.add_argument("--snap", type=int, default=99)
    parser.add_argument("--index", required=True)
    parser.add_argument(
        "--catalog",
        default="/sscratch/maqlin/TNG300-1-Dark/Spin_profile/diffz/TNG300_IdMxyzvs_M10.5_Group.snap99.txt",
    )
    parser.add_argument("--halo", type=int, default=0)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--reference",
        default="/sscratch/maqlin/TNG300-1-Dark/Spin_profile/diffz/TNG300_snap099_M10.5_all_bound_0_4Rvir_n_Spin3_Vel3.txt",
    )
    parser.add_argument("--reference-lines", type=int, default=32)
    args = parser.parse_args()

    snapshot = TNGSnapshot(args.base, args.snap)
    snapshot.attach_index(args.index)
    halo = read_catalog(args.catalog, max_rows=args.halo + 1)[args.halo]
    profile = compute_spin_profile(snapshot, halo, rmax=4.0, nbins=16)
    profile.write(args.out)
    print(
        f"rvir={profile.rvir:.8f} N={profile.n_selected} "
        f"bound={profile.n_bound} unbound={profile.n_unbound}"
    )
    with open(args.reference, "r", encoding="utf-8") as handle:
        reference = "".join(next(handle) for _ in range(args.reference_lines))
    got = profile.text.splitlines()
    ref = reference.splitlines()
    if profile.text == reference:
        print(f"MATCH reference ({len(got)} lines)")
        return
    mismatches = [(i, a, b) for i, (a, b) in enumerate(zip(got, ref)) if a != b]
    print(f"DIFFERENCE against reference: {len(mismatches)} / {len(ref)} lines")
    for i, a, b in mismatches[:8]:
        print(f"line {i + 1}")
        print(" got", a)
        print(" ref", b)
    if len(got) != len(ref):
        print(f"line count got={len(got)} ref={len(ref)}")
    raise SystemExit(1)


if __name__ == "__main__":
    main()
