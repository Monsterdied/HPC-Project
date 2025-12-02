#!/bin/bash
#SBATCH -J bcast
#SBATCH -D ./
#SBATCH -o ./%x.%j.out
#SBATCH -e ./%x.%j.err
#SBATCH --get-user-env
#SBATCH --export=NONE
#SBATCH --clusters=inter
#SBATCH --partition=cm4_inter
#SBATCH --ntasks=64
#SBATCH --cpus-per-task=1
#SBATCH --time=00:10:00
#SBATCH --mail-user=m.buenstorf@tum.de
module load slurm_setup
#module load openmpi/5.0.8-gcc13
module load intel-toolkit

for i in {1..8}; do
        let num_nodes=8*$i
        echo "-----NODES: $num_nodes---"
        mpiexec -n $num_nodes ../build/src/assignment_3/assignment_3_broadcast | grep -e "^\(\[\|\-\)"
done
