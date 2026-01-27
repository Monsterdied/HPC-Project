#!/bin/bash
#SBATCH -J scale
#SBATCH -D ./
#SBATCH -o ./%x.%j.%N.out
#SBATCH -e ./%x.%j.%N.err
#SBATCH --clusters=cm4
#SBATCH --partition=cm4_std
#SBATCH --qos=cm4_std
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=56
#SBATCH --time=00:15:00
#SBATCH --export=NONE
#SBATCH --get-user-env
#SBATCH --mail-user=

module load slurm_setup
module load intel-toolkit
module load lrztools/3.0
module load intel-vtune

export I_MPI_ASYNC_PROGRESS=1
export I_MPI_ASYNC_PROGRESS_PIN=55,111
export I_MPI_PIN_PROCESSOR_EXCLUDE_LIST=55,111,112-223

export I_MPI_PIN_DOMAIN=55
export I_MPI_PIN_ORDER=compact
export I_MPI_DEBUG=5

# --- Execution ---
export OMP_NUM_THREADS=55
export OMP_PLACES=cores
export OMP_PROC_BIND=close

mpiexec -n $SLURM_NTASKS ../SWE/build/SWE-MPI-Runner -x 6000 -y 6000 -n 50
# For profiling
#mpiexec -n $SLURM_NTASKS vtune -collect hotspots -r vtune_mpi -- ./SWE/build/SWE-MPI-Runner -x 6000 -y 6000 -n 50
