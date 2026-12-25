#!/bin/bash
# Часть 2.4, конфигурация 2: гибрид — процесс MPI на узел, 14 потоков OpenMP.
# Число узлов: sbatch --nodes=8 slurm/hybrid.sh
#SBATCH --job-name=cg_hybrid
#SBATCH --partition=test
#SBATCH --time=0-00:15:00
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=14

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OMP_PROC_BIND=close OMP_PLACES=cores
srun --cpu-bind=cores ./bin/matvec_hybrid --M 56000 --N 40000 --repeats 20
srun --cpu-bind=cores ./bin/cg_hybrid --N 40000 --tol 0 --maxiter 200
