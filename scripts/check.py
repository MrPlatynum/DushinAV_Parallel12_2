#!/usr/bin/env python3
"""
Проверка части 2 (python scripts/check.py из lab12_2, около 5 секунд; программы должны быть собраны):

- hello_hybrid: у каждого процесса столько потоков, сколько задано;
- matvec_hybrid: выборка строк совпадает с последовательным A x (неровные размеры, разные p x t);
- cg_hybrid: невязка и ошибка решения меньше 1e-9, число итераций и решение почти не зависят от p x t.
"""

import sys

from launch import run, run_text

CONFIGS = [(1, 1), (1, 4), (2, 3), (3, 2), (4, 1), (5, 2), (7, 1)]


def main():
    failures = 0

    def report(ok, text):
        nonlocal failures
        failures += not ok
        print(f"{'OK  ' if ok else 'FAIL'} {text}", flush=True)

    for p, t in ((2, 4), (3, 2)):
        out = run_text("hello_hybrid", p, t)
        report(
            "threads: OK" in out,
            f"hello_hybrid {p} x {t}: every process has {t} threads",
        )

    for p, t in CONFIGS:
        for M, N in ((1001, 777), (37, 2000)):
            row = run("matvec_hybrid", p, t, args=("--M", M, "--N", N, "--repeats", 3))
            report(
                row["check_diff"] < 1e-12,
                f"matvec {p} x {t}, {M} x {N}: max diff {row['check_diff']:.1e}",
            )

    reference = None
    for p, t in CONFIGS:
        for N in (37, 1001):
            row = run("cg_hybrid", p, t, args=("--N", N, "--tol", 1e-12))
            ok = row["residual"] < 1e-9 and row["error"] < 1e-9
            if N == 1001:
                reference = reference or row
                ok &= abs(row["iterations"] - reference["iterations"]) <= 1
            report(ok, f"cg {p} x {t}, N = {N}: {row['iterations']} it., residual {row['residual']:.1e}, "
                       f"error {row['error']:.1e}")  # fmt: skip

    print("ALL OK" if failures == 0 else f"{failures} FAILED")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
