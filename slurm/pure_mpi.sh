#!/bin/bash
# Часть 2.4, конфигурация 1: чистый MPI — 14 процессов на узел, по одному ядру.
# Число узлов: sbatch --nodes=8 slurm/pure_mpi.sh
#SBATCH --job-name=cg_pure_mpi
#SBATCH --partition=test
#SBATCH --time=0-00:15:00
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=14
#SBATCH --cpus-per-task=1

export OMP_NUM_THREADS=1
srun --cpu-bind=cores ./bin/matvec_hybrid --M 56000 --N 40000 --repeats 20
srun --cpu-bind=cores ./bin/cg_hybrid --N 40000 --tol 0 --maxiter 200
