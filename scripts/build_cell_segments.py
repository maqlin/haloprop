#!/usr/bin/env python3
"""Build the 1 Mpc/h cell-segment index for one TNG snapshot.

This reads every PartType1/Coordinates array once. It does not rewrite the
particle files. Run it as a batch job: the TNG300-1 coordinate read is about
375 GB.
"""

from __future__ import annotations

import argparse

from haloprop.io.cellseg import build_cell_segments
from haloprop.io.tng import TNGSnapshot


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="/hscratch/maqlin/TNG300-1-Dark")
    parser.add_argument("--snap", type=int, default=99)
    parser.add_argument("--out", required=True, help="Path prefix, without suffix")
    parser.add_argument("--cell-size", type=float, default=1.0)
    parser.add_argument("--file-start", type=int, default=0)
    parser.add_argument("--file-end", type=int, default=None)
    args = parser.parse_args()
    snapshot = TNGSnapshot(args.base, args.snap)
    build_cell_segments(
        snapshot,
        args.out,
        cell_size=args.cell_size,
        file_start=args.file_start,
        file_end=args.file_end,
    )


if __name__ == "__main__":
    main()
