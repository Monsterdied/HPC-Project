#!/bin/bash
#SBATCH -J scaling
#SBATCH -D ./
#SBATCH -o ./%x.%j.%N.out
#SBATCH -e ./%x.%j.%N.err
#SBATCH --get-user-env
#SBATCH --export=NONE
#SBATCH --clusters=cm4
#SBATCH --partition=cm4_tiny
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=56
#SBATCH --time=10:00:00
#SBATCH --mail-user=go35fin@mytum.de

module load slurm_setup
module load lrztools/3.0
module list

BENCH_EXE="./hpc-g2/build/src/assignment_2/assignment_2_matrixMul"

for (( T=56; T>=1; T-- ))
do
    echo "-----------------------------------------------------"
    echo "Running benchmark with OMP_NUM_THREADS=$T"
    echo "-----------------------------------------------------"

    export OMP_NUM_THREADS=$T

    srun $BENCH_EXE --benchmark_filter="OMP-Task-AVX-MatMul-Double/4096" --benchmark_min_time=30x
done

export OMP_NUM_THREADS=56
#srun $BENCH_EXE --benchmark_filter="Task"

echo "Benchmark loop finished."
exit $?