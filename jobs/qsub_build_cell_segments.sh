#!/bin/bash
#PBS -N haloprop_cells
#PBS -V
#PBS -lselect=1:ncpus=4:mpiprocs=1:mem=128gb
#PBS -l walltime=24:00:00
#PBS -j oe
# One full read of TNG300-1 snapshot 99 coordinates, then last-halo 1 Rvir beta.
set -euo pipefail
cd /home/maqlin/proj_fun
export PYTHONPATH=/home/maqlin/proj_fun/src
/home/maqlin/anaconda3/bin/python3 scripts/build_cell_segments.py \
  --base /hscratch/maqlin/TNG300-1-Dark \
  --snap 99 \
  --cell-size 1.0 \
  --out /sscratch/maqlin/TNG300-1-Dark/haloprop_cache/snap099_cell_segments
/home/maqlin/anaconda3/bin/python3 scripts/bench_cell_rvir.py \
  --base /hscratch/maqlin/TNG300-1-Dark \
  --snap 99 \
  --index /sscratch/maqlin/TNG300-1-Dark/haloprop_cache/snap099_cell_segments \
  --out /sscratch/maqlin/TNG300-1-Dark/haloprop_cache/snap099_cell_segments.bench.txt
