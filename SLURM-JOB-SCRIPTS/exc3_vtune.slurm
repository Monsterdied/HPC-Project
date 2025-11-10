#!/bin/bash
#SBATCH -J hpcdquicksort
#SBATCH -D ./
#SBATCH -o ./%x.%j.%N.out
#SBATCH -e ./%x.%j.%N.err
#SBATCH --get-user-env
#SBATCH --export=NONE
#SBATCH --clusters=cm4
#SBATCH --partition=cm4_tiny
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=23
#SBATCH --time=00:10:00
#SBATCH --mail-user=go35yej@mytum.de
module load slurm_setup
module load lrztools/3.0
module load intel-oneapi-vtune
module list

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
vtune -collect hotspots -result-dir vtune_results_23_0.5_cores_hotsopts -- ./hpc-g2/build/src/assignment_2/assignment_2_quicksort --benchmark_filter="QuickSort-Parallel"
vtune -collect memory-consumption -result-dir vtune_results_23_0.5_cores_memmory_consumtion -- ./hpc-g2/build/src/assignment_2/assignment_2_quicksort --benchmark_filter="QuickSort-Parallel"
vtune -collect threading -result-dir vtune_results_23_0.5_cores_threading -- ./hpc-g2/build/src/assignment_2/assignment_2_quicksort --benchmark_filter="QuickSort-Parallel"
vtune -collect microarchitecture-exploration -result-dir vtune_results_23_0.5_cores_architecture -- ./hpc-g2/build/src/assignment_2/assignment_2_quicksort --benchmark_filter="QuickSort-Parallel"
exit $?
