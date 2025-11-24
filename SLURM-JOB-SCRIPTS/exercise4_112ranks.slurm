#!/bin/bash
#SBATCH -J bigconjugatebench
#SBATCH -D ./
#SBATCH -o ./%x.%j.%N.out
#SBATCH -e ./%x.%j.%N.err
#SBATCH --get-user-env
#SBATCH --clusters=cm4
#SBATCH --partition=cm4_tiny
#SBATCH --qos=cm4_tiny
#SBATCH --ntasks=112
#SBATCH --time=05:00:00
#SBATCH --mail-user=go35fin@mytum.de

module load slurm_setup
module load lrztools/3.0
module load intel-toolkit
module list

export I_MPI_PIN=1
export I_MPI_PIN_DOMAIN=core
unset I_MPI_PMI_LIBRARY

EXE="../build/src/assignment_3/assignment_3_conjugateGradient"

declare -a topologies=("112 1" "56 2" "28 4" "16 7" "8 14" "14 8" "7 16" "4 28" "2 56" "1 112")

declare -a sizes=(
    "0.004484305 Tiny_224"        # 224 / 112 = 2
    "0.001788909 VerySmall_560"   # 560 / 112 = 5
    "0.000893655 Small_1120"
    "0.000223264 Medium_4480"
    "0.000074410 XL_13440"        # 13440 / 112 = 120
)

echo "Starting Benchmark with 112 Ranks..."
echo "------------------------------------"

for topo in "${topologies[@]}"; do
    set -- $topo
    RX=$1
    RY=$2

    for size_conf in "${sizes[@]}"; do
        set -- $size_conf
        MW=$1
        DESC=$2

        GLOBAL_PTS=${DESC##*_}

        SUB_X=$(( GLOBAL_PTS / RX ))
        SUB_Y=$(( GLOBAL_PTS / RY ))

        echo "Running: ${DESC}"
        echo "  - Topology: ${RX} x ${RY} ranks"
        echo "  - Global:   ${GLOBAL_PTS} x ${GLOBAL_PTS}"
        echo "  - Subgrid:  ${SUB_X} x ${SUB_Y} per rank"
        echo "  - Mesh:     ${MW}"

        mpiexec -n 112 $EXE \
            --ranks_x $RX \
            --ranks_y $RY \
            --meshwidth $MW \
            --maxIterations 1000000000 \
            --epsilon 1e-4

        echo "------------------------------------"
    done
done

exit 0
