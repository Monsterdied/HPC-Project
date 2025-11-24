#!/bin/bash
#SBATCH -J cgtest
#SBATCH -D ./
#SBATCH -o ./%x.%j.%N.out
#SBATCH -e ./%x.%j.%N.err
#SBATCH --get-user-env
#SBATCH --clusters=serial
#SBATCH --partition=serial_std
#SBATCH --ntasks=9
#SBATCH --time=00:05:00
#SBATCH --mail-user=go35fin@mytum.de

module load slurm_setup
module load lrztools/3.0
module load intel-toolkit
module list

export I_MPI_PIN=1
export I_MPI_PIN_DOMAIN=core
unset I_MPI_PMI_LIBRARY

EXE="../build/test/test_mpi_hpc"
        # Run MPI Exec
        mpiexec -n 9 $EXE

exit 0
