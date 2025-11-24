#!/bin/bash
#SBATCH -J bcasttwo
#SBATCH -D ./
#SBATCH -o ./%x.%j.%N.out
#SBATCH -e ./%x.%j.%N.err
#SBATCH --get-user-env
#SBATCH --export=NONE
#SBATCH --clusters=cm4
#SBATCH --partition=cm4_std
#SBATCH --qos=cm4_std
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=16
#SBATCH --cpus-per-task=10
#SBATCH --time=00:03:00
#SBATCH --mail-user=m.buenstorf@tum.de
module load slurm_setup
#module load openmpi/5.0.8-gcc13
module load intel-toolkit

for i in {1..8}; do
        let num_nodes=2*$i
        echo "-----NODES: 4*$num_nodes---"
        mpiexec -perhost $num_nodes ../build/src/assignment_3/assignment_3_broadcast | grep -e "^\(\[\|\-\)"
done
