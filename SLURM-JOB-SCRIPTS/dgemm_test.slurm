#!/bin/bash
#SBATCH -J test
#SBATCH -D ./
#SBATCH -o ./%x.%j.%N.out
#SBATCH -e ./%x.%j.%N.err
#SBATCH --get-user-env
#SBATCH --export=NONE
#SBATCH --clusters=cm4
#SBATCH --partition=cm4_tiny
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=56
#SBATCH --time=00:10:00
#SBATCH --mail-user=go35fin@mytum.de
module load slurm_setup
module load lrztools/3.0
module list

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
srun ./hpc-g2/build/test/test_hpc
exit $?