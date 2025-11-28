#!/bin/bash
#SBATCH -J hpcpi
#SBATCH -D ./
#SBATCH -o ./%x.%j.out
#SBATCH -e ./%x.%j.err
#SBATCH --get-user-env
#SBATCH --export=NONE
#SBATCH --clusters=inter
#SBATCH --partition=cm4_inter
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --time=00:15:00
#SBATCH --mail-user=m.buenstorf@tum.de
module load slurm_setup

echo "--------------------------Basic speedup"
echo "------------Sequential"
export OMP_NUM_THREADS="1";../build/src/assignment_2/assignment_2_shared_pi --benchmark_filter="Pi-Serial"

echo "------------Critical"
export OMP_NUM_THREADS="64";../build/src/assignment_2/assignment_2_shared_pi --benchmark_filter="Pi-ParallelCritical/"

echo "------------Reduction"
export OMP_NUM_THREADS="64";../build/src/assignment_2/assignment_2_shared_pi --benchmark_filter="Pi-ParallelReduction/"


echo "--------------------------Strong scaling"
echo ""
echo "-----------Critical"
for i in {1..16}; do
	let num_cpu=4*$i
	echo ""
	echo "----CPU: $num_cpu----"
	export OMP_NUM_THREADS="$num_cpu";../build/src/assignment_2/assignment_2_shared_pi --benchmark_filter="Pi-ParallelCritical/10"
done

echo "-----------Reduction"
for i in {1..16}; do
	let num_cpu=4*$i
	echo ""
	echo "----CPU: $num_cpu----"
	export OMP_NUM_THREADS="$num_cpu";../build/src/assignment_2/assignment_2_shared_pi --benchmark_filter="Pi-ParallelReduction/10"
done

echo "--------------------------Weak scaling"
echo ""
echo "-----------Critical"
for i in {1..16}; do
	let num_cpu=4*$i
	echo ""
	echo "----CPU: $num_cpu----"
	export OMP_NUM_THREADS="$num_cpu";../build/src/assignment_2/assignment_2_shared_pi --benchmark_filter="Pi-ParallelCriticalDoubling/$num_cpu\$"
done

echo "-----------Reduction"
for i in {1..16}; do
	let num_cpu=4*$i
	echo ""
	echo "----CPU: $num_cpu----"
	export OMP_NUM_THREADS="$num_cpu";../build/src/assignment_2/assignment_2_shared_pi --benchmark_filter="Pi-ParallelReductionDoubling/$num_cpu\$"
done

