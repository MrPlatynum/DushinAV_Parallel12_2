#!/bin/bash
# Серия для части 2.4: 1, 2, 4, 8 узлов; на узле 14 ядер, разбиения 14 x 1, 2 x 7, 1 x 14.
# Запуск из lab12_2 после make: bash slurm/sweep.sh
mkdir -p logs
for nodes in 1 2 4 8; do
    for split in "14 1" "2 7" "1 14"; do
        set -- $split
        sbatch --nodes=$nodes --ntasks-per-node=$1 --cpus-per-task=$2 \
            --output=logs/cg_${nodes}n_${1}x${2}_%j.out slurm/hybrid.sh
    done
done
