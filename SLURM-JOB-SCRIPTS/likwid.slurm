#!/bin/bash
#SBATCH -J hpclikwid
#SBATCH -D ./
#SBATCH -o ./%x.%j.out
#SBATCH -e ./%x.%j.err
#SBATCH --get-user-env
#SBATCH --export=NONE
#SBATCH --clusters=serial
#SBATCH --partition=serial_std
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:10:00
#SBATCH --mail-user=m.buenstorf@tum.de
module load slurm_setup
module load likwid/5.3.0-gcc13-perf
likwid-perfctr -C 0 -g CYCLE_STALLS -m ../build/src/assignment_1/assignment_1_game 100000 10000
likwid-perfctr -C 0 -g MEM -m ../build/src/assignment_1/assignment_1_game 100000 10000
likwid-perfctr -C 0 -g L2_CACHE -m ../build/src/assignment_1/assignment_1_game 100000 10000
likwid-perfctr -C 0 -g FLOPS_DP -m ../build/src/assignment_1/assignment_1_game 100000 10000
likwid-perfctr -C 0 -g FLOPS_AVX -m ../build/src/assignment_1/assignment_1_game 100000 10000
likwid-perfctr -C 0 -g L3 -m ../build/src/assignment_1/assignment_1_game 100000 10000
likwid-perfctr -C 0 -g L2 -m ../build/src/assignment_1/assignment_1_game 100000 10000
