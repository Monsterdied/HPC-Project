#!/bin/bash
#SBATCH -J single
#SBATCH -D ./
#SBATCH -o ./%x.%j.%N.out
#SBATCH -e ./%x.%j.%N.err
#SBATCH --get-user-env
#SBATCH --export=NONE
#SBATCH --clusters=cm4
#SBATCH --partition=cm4_tiny
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=56
#SBATCH --time=1:00:00
#SBATCH --mail-user=go35fin@mytum.de

module load slurm_setup
module load lrztools/3.0
module list

BENCH_EXE="./hpc-g2/build/src/assignment_2/assignment_2_matrixMul"

export OMP_NUM_THREADS=56
srun $BENCH_EXE --benchmark_filter="Task"

exit $?