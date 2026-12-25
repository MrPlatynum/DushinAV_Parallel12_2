#!/usr/bin/env python3
"""
Замеры части 2 (python scripts/benchmark.py из lab12_2, около 3 минут; на время замеров закройте тяжёлые
программы). Результаты — report/raw/runs.json, графики и таблицы строит analyze.py.

Для каждой конфигурации p x t — умножение матрицы на вектор (три размера) и итерация МСГ (три размера).
Конфигурации: все разбиения p x t = c для c = 1, 2, 4, 6, 12, плюс 1 x 3, 1 x 8, 9 x 1, все с привязкой
(PIN_DOMAIN=omp), и пять конфигураций без привязки. Три круга, внутри круга — по очереди.
"""

import json
import sys

from launch import ROOT, run

RAW = ROOT / "report" / "raw"
SPLITS = [(p, c // p) for c in (1, 2, 4, 6, 12) for p in range(1, c + 1) if c % p == 0]
PINNED = SPLITS + [(1, 3), (1, 8), (9, 1)]
UNPINNED = [(1, 6), (6, 1), (2, 6), (4, 3), (12, 1)]
MATVEC = [(12000, 8000, 10), (4000, 3000, 50), (1500, 1000, 300)]  # M, N, повторов
CG = [(8000, 20), (3000, 100), (1000, 300)]  # N, итераций
ROUNDS = 3


def measure(p, t, pin):
    rows = []
    for M, N, repeats in MATVEC:
        rows.append(
            run("matvec_hybrid", p, t, pin, ("--M", M, "--N", N, "--repeats", repeats))
        )
    for N, iterations in CG:
        rows.append(
            run("cg_hybrid", p, t, pin, ("--N", N, "--tol", 0, "--maxiter", iterations))
        )
    return rows


def main():
    configs = [(p, t, True) for p, t in PINNED] + [(p, t, False) for p, t in UNPINNED]
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else ROUNDS
    RAW.mkdir(parents=True, exist_ok=True)
    results = []
    for k in range(rounds):
        for p, t, pin in configs:
            rows = measure(p, t, pin)
            for row in rows:
                row.update(pin=pin, round=k)
            results += rows
            (RAW / "runs.json").write_text(
                json.dumps(results, indent=1), encoding="utf-8"
            )
            mv = "  ".join(f"{r['ms']:8.3f}" for r in rows[:3])
            cg = "  ".join(f"{r['iteration_ms']:8.3f}" for r in rows[3:])
            print(f"round {k} p={p:<2d} t={t:<2d} pin={'omp' if pin else 'no '}  matvec ms: {mv}  cg ms: {cg}",
                  flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
