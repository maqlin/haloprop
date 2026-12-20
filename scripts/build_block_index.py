#!/usr/bin/env python3
"""Build the block bounding-box index for one TNG snapshot.

This reads every PartType1/Coordinates array once and writes file_id, offset,
count, bmin, and bmax. Run it as a batch job.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from haloprop.io.spatial import BlockIndex, merge_indexes
from haloprop.io.tng import TNGSnapshot


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="/hscratch/maqlin/TNG300-1-Dark")
    parser.add_argument("--snap", type=int, default=99)
    parser.add_argument("--out", required=True)
    parser.add_argument("--block-size", type=int, default=65536)
    parser.add_argument("--file-start", type=int, default=0)
    parser.add_argument("--file-end", type=int, default=None)
    parser.add_argument("--merge", nargs="*", default=None, help="combine partial indexes and exit")
    args = parser.parse_args()
    if args.merge:
        merge_indexes(args.merge, args.out)
        return
    snapshot = TNGSnapshot(args.base, args.snap)
    BlockIndex.build(
        snapshot,
        args.out,
        block_size=args.block_size,
        file_start=args.file_start,
        file_end=args.file_end,
    )


if __name__ == "__main__":
    main()
