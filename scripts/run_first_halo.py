#!/usr/bin/env python3
"""Compute the 0-4 Rvir spin profile of one catalog halo and compare it."""

from __future__ import annotations

import argparse

from haloprop.catalog import read_catalog
from haloprop.io.tng import TNGSnapshot
from haloprop.properties.spin import compute_spin_profile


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
    profile = compute_spin_profile(snapshot, halo, rmax=4.0, nbins=16, legacy_order=True)
    profile.write(args.out)
    print(
        f"rvir={profile.rvir:.8f} N={profile.n_selected} "
        f"bound={profile.n_bound} unbound={profile.n_unbound}"
    )
    with open(args.reference, "r", encoding="utf-8") as handle:
        reference = "".join(next(handle) for _ in range(args.reference_lines))
    if profile.text == reference:
        print("MATCH reference")
    else:
        print("DIFFERENCE against reference")
        got = profile.text.splitlines()
        ref = reference.splitlines()
        for i, (a, b) in enumerate(zip(got, ref)):
            if a != b:
                print(f"line {i+1}")
                print(" got", a)
                print(" ref", b)
                break
        raise SystemExit(1)


if __name__ == "__main__":
    main()
