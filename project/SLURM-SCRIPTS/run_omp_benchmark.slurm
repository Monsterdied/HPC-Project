#!/bin/bash
#SBATCH -J ompi_v4_500_to_3500_omp_not_dynamic
#SBATCH -D ./
#SBATCH -o ./%x.%j.%N.out
#SBATCH --clusters=cm4
#SBATCH --partition=cm4_tiny
#SBATCH --qos=cm4_tiny
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=112
#SBATCH --time=00:30:00
#SBATCH --export=NONE
#SBATCH --get-user-env
#SBATCH --mail-user=go35yej@mytum.de

module load slurm_setup
module load intel-toolkit
module load lrztools/3.0
module load intel-vtune
#module load valgrind/3.23.0-gcc13-impi
# --- Execution ---
export OMP_NUM_THREADS=112
export OMP_PLACES=cores
export OMP_PROC_BIND=close

# Define the sweep parameters
START_SIZE=500
END_SIZE=3500
STEP=500
NUM_TIMESTEPS=50

echo "Starting SWE benchmark sweep from ${START_SIZE}x${START_SIZE} to ${END_SIZE}x${END_SIZE}"

# Loop through different grid sizes
for ((size=$START_SIZE; size<=$END_SIZE; size+=STEP)); do
    echo "=========================================="
    echo "Running with grid size: ${size}x${size}"
    echo "=========================================="
    
    # Run the simulation
    mpiexec -n $SLURM_NTASKS ./../afonsop/baseline/SWE/build/SWE-MPI-Runner \
        -x $size \
        -y $size \
        -n $NUM_TIMESTEPS
    
    # Add a small pause between runs
    sleep 2
done

echo "=========================================="
echo "Benchmark sweep completed!"
echo "=========================================="
