#!/bin/bash
#PBS -N haloprop_index
#PBS -V
#PBS -lselect=1:ncpus=4:mpiprocs=1:mem=32gb
#PBS -j oe
# One full read of TNG300-1 snapshot 99 coordinates (~375 GB).
cd /home/maqlin/proj_fun
export PYTHONPATH=/home/maqlin/proj_fun/src
/home/maqlin/anaconda3/bin/python3 scripts/build_block_index.py \
  --base /hscratch/maqlin/TNG300-1-Dark \
  --snap 99 \
  --out /sscratch/maqlin/TNG300-1-Dark/haloprop_cache/snap099_block_index.npz
