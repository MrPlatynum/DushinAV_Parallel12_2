#!/bin/bash
# Часть 2.1: гибридный «Hello World» — 2 узла, по процессу MPI на узел, по 4 потока OpenMP.
#SBATCH --job-name=hybrid_hello
#SBATCH --partition=test
#SBATCH --time=0-00:05:00
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OMP_PROC_BIND=close OMP_PLACES=cores
srun --cpu-bind=cores ./bin/hello_hybrid
