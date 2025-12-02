#!/bin/bash
#SBATCH -J Scalasca_manual
#SBATCH -D ./
#SBATCH -o ./%x.%j.%N.out
#SBATCH -e ./%x.%j.%N.err
#SBATCH --get-user-env
#SBATCH --clusters=cm4
#SBATCH --partition=cm4_tiny
#SBATCH --ntasks=112
#SBATCH --time=00:30:00
#SBATCH --mail-user=go35yej@mytum.de
#module purge
module purge
module load stack/24.5.0 arch=icelake
module load slurm_setup
module load lrztools/3.0
module list
echo "testing"
echo "------------------------------------"

module load stack/24.5.0
module load scalasca/2.6.1-gcc14-ompi scorep/8.4-gcc14-ompi

# 2. Run the code
# We use 'scalasca -analyze' here so it prepares the data for the GUI later.
# Replace <arguments> with your matrix size or other inputs.
#scalasca -analyze mpirun -n 4 ./assignment_3_conjugateGradient 1000

#module load stack/24.5.0
#module load scalasca/2.6.1-gcc14-impi scorep/8.4-gcc14-impi
export SCOREP_ENABLE_PROFILING=true
export SCOREP_ENABLE_TRACING=false
export SCOREP_METRIC_RUSAGE="ru_maxrss"
export SCOREP_TOTAL_MEMORY=4G
export SCOREP_EXPERIMENT_DIRECTORY="./scorep_manual_profiling_results"

scalasca -analyze mpiexec -n 112 ../build_with_profiler_manual/src/assignment_3/assignment_3_conjugateGradient_profiled  --ranks_x 14 --ranks_y 8 --meshwidth 0.00223264 --maxIterations 500 --epsilon 1e-4
exit $?
