#!/bin/bash
#SBATCH -J hpcdgemm
#SBATCH -D ./
#SBATCH -o ./%x.%j.out
#SBATCH -e ./%x.%j.err
#SBATCH --get-user-env
#SBATCH --export=NONE
#SBATCH --clusters=serial
#SBATCH --partition=serial_std
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:10:00
#SBATCH --mail-user=m.buenstorf@tum.de
module load slurm_setup
../build/src/assignment_1/assignment_1_matrixMul
