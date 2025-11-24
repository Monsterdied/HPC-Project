#!/bin/bash
#SBATCH -J xlconjugatebench
#SBATCH -D ./
#SBATCH -o ./%x.%j.%N.out
#SBATCH -e ./%x.%j.%N.err
#SBATCH --get-user-env
#SBATCH --clusters=cm4
#SBATCH --partition=cm4_std
#SBATCH --qos=cm4_std
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=112
#SBATCH --time=06:00:00
#SBATCH --mail-user=go35fin@mytum.de

module load slurm_setup
module load lrztools/3.0
module load intel-toolkit
module list

export I_MPI_PIN=1
export I_MPI_PIN_DOMAIN=core
unset I_MPI_PMI_LIBRARY

EXE="../build/src/assignment_3/assignment_3_conjugateGradient"

declare -a topologies=(
    "224 1"
    "112 2"
    "56 4"
    "32 7"
    "28 8"
    "16 14"
    "14 16"
    "8 28"
    "7 32"
    "4 56"
    "2 112"
    "1 224"
)

declare -a sizes=(
    "0.004484305 Tiny_224"        # 224 / 224 = 1 per rank
    "0.002237136 VerySmall_448"   # 448 / 224 = 2 per rank
    "0.000893655 Small_1120"      # 1120 / 224 = 5 per rank
    "0.000223264 Medium_4480"     # 4480 / 224 = 20 per rank
    "0.000074410 XL_13440"        # 13440 / 224 = 60 per rank
)

# --- BENCHMARK LOOP ---

echo "Starting Benchmark with 224 Ranks (2 Nodes)..."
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

        mpiexec -n 224 $EXE \
            --ranks_x $RX \
            --ranks_y $RY \
            --meshwidth $MW \
            --maxIterations 2000 \
            --epsilon 1e-4

        echo "------------------------------------"
    done
done

exit 0
