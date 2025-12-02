#!/bin/bash
#SBATCH -J sdpinning
#SBATCH -D ./
#SBATCH -o ./%x.%j.%N.out
#SBATCH -e ./%x.%j.%N.err
#SBATCH --get-user-env
#SBATCH --export=NONE
#SBATCH --clusters=cm4
#SBATCH --partition=cm4_std
#SBATCH --qos=cm4_std
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=56
#SBATCH --time=00:01:00
#SBATCH --mail-user=go35fin@mytum.de

module avail
module load slurm_setup
module load lrztools/3.0
#module load intel-mpi/2021.9.0
#module load openmpi/4.1.8-gcc13
module load intel-toolkit
module list

export SLURM_CPU_BIND=none
export OMP_NUM_THREADS=2
export OMP_PLACES="{0,55,56,111}"
export OMP_PROC_BIND=true
export I_MPI_PIN_ORDER=spread

export I_MPI_DEBUG=5

mpiexec -n 4 ./hpc-g2/build/src/assignment_3/assignment_3_pinning

exit $?
