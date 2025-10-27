#!/bin/bash
#SBATCH -J hpcdgemm
#SBATCH -D ./
#SBATCH -o ./%x.%j.%N.out
#SBATCH -e ./%x.%j.%N.err
#SBATCH --get-user-env
#SBATCH --export=NONE
#SBATCH --clusters=serial
#SBATCH --partition=serial_std
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:10:00
#SBATCH --mail-user=go35fin@mytum.de
module load slurm_setup
../build/src/assignment_1/assignment_1_convolution
../build/src/assignment_1/assignment_1_convolution --mode simd
../build/src/assignment_1/assignment_1_convolution --mode asm
