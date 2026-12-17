#!/bin/bash
#PBS -N haloprop_halo0
#PBS -V
#PBS -lselect=1:ncpus=16:mpiprocs=1:mem=128gb
#PBS -j oe
# Barnes-Hut potential of the first halo, about 7e7 particles inside 4 Rvir.
cd /home/maqlin/proj_fun
export PYTHONPATH=/home/maqlin/proj_fun/src
export OMP_NUM_THREADS=16
/home/maqlin/anaconda3/bin/python3 scripts/run_first_halo.py \
  --index /sscratch/maqlin/TNG300-1-Dark/haloprop_cache/snap099_block_index.npz \
  --out /sscratch/maqlin/TNG300-1-Dark/haloprop_cache/halo0_spin.txt
