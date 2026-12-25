#!/usr/bin/env python3
"""
Таблицы report/*.csv и графики report/*.png по report/raw/runs.json (python scripts/analyze.py из lab12_2).
Время конфигурации — лучший из кругов замера (посторонняя нагрузка может только замедлить); S и E — относительно
1 процесса с 1 потоком.
"""

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "report" / "raw"
OUT = ROOT / "report"
MATVEC = {
    12000: "L: 12000 x 8000, 768 МБ",
    4000: "M: 4000 x 3000, 96 МБ",
    1500: "S: 1500 x 1000, 12 МБ",
}
CG = {
    8000: "L: 8000 x 8000, 512 МБ",
    3000: "M: 3000 x 3000, 72 МБ",
    1000: "S: 1000 x 1000, 8 МБ",
}


def load():
    groups = defaultdict(list)
    for row in json.loads((RAW / "runs.json").read_text(encoding="utf-8")):
        size = row["M"] if row["prog"] == "matvec" else row["N"]
        groups[(row["prog"], size, row["p"], row["t"], row["pin"])].append(row)
    table = {}
    for key, runs in groups.items():
        field = "ms" if key[0] == "matvec" else "iteration_ms"
        best = min(runs, key=lambda r: r[field])
        values = [r[field] for r in runs]
        table[key] = {"ms": best[field], "spread": max(values) / min(values) - 1, "cpu": best["cpu_util"],
                      "comm": best.get("comm_ms", best.get("gather_ms", 0.0))}  # fmt: skip
    return table


def write_csv(name, header, rows):
    with open(OUT / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def configs_csv(table):
    rows = []
    keys = sorted({k[2:] for k in table})
    for p, t, pin in keys:
        line = [p * t, p, t, "omp" if pin else "no"]
        for prog, sizes in (("matvec", MATVEC), ("cg", CG)):
            for size in sizes:
                e = table.get((prog, size, p, t, pin))
                base = table[(prog, size, 1, 1, True)]["ms"]
                if e is None:
                    line += ["", "", "", "", ""]
                    continue
                S = base / e["ms"]
                share = e["comm"] / e["ms"] if prog == "cg" else ""
                line += [f"{e['ms']:.4g}", f"{S:.2f}", f"{S / (p * t):.2f}", f"{e['cpu']:.2f}",
                         f"{share:.2f}" if share != "" else f"{e['spread']:.2f}"]  # fmt: skip
        rows.append(line)
    header = ["cores", "p", "t", "pin"]
    for prog, sizes in (("matvec", MATVEC), ("cg", CG)):
        for size in sizes:
            k = f"{prog}_{size}"
            last = "comm_share" if prog == "cg" else "spread"
            header += [f"{k}_ms", f"{k}_S", f"{k}_E", f"{k}_cpu_util", f"{k}_{last}"]
    write_csv("configs", header, rows)


def threads_plot(table):
    ts = sorted(
        t
        for (prog, size, p, t, pin) in table
        if prog == "cg" and size == 8000 and p == 1 and pin
    )
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for prog, sizes, style in (("matvec", MATVEC, "o-"), ("cg", CG, "s--")):
        for size, label in sizes.items():
            base = table[(prog, size, 1, 1, True)]["ms"]
            name = "A x" if prog == "matvec" else "итерация МСГ"
            ax.plot(
                ts,
                [base / table[(prog, size, 1, t, True)]["ms"] for t in ts],
                style,
                label=f"{name}, {label}",
            )
    ax.plot(ts, ts, ":", color="grey", label="линейное")
    ax.set_ylim(0, 12.5)
    ax.set_xticks(ts)
    ax.set_xlabel("потоков OpenMP в одном процессе")
    ax.set_ylabel("ускорение относительно 1 потока")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    ax.set_title("Один процесс: влияние числа потоков OpenMP")
    fig.tight_layout()
    fig.savefig(OUT / "threads.png", dpi=130)
    plt.close(fig)


def configs_plot(table, prog, sizes, name, title):
    splits = sorted({(p, t) for (pr, s, p, t, pin) in table if pr == prog and pin})
    cores = sorted(
        {p * t for p, t in splits if (p, 1) in splits or (1, p * t) in splits}
    )
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    for col, (size, label) in enumerate(sizes.items()):
        base = table[(prog, size, 1, 1, True)]["ms"]
        series = {
            "чистый MPI (t = 1)": [
                (c, table[(prog, size, c, 1, True)]["ms"])
                for c in cores
                if (c, 1) in splits
            ],
            "один процесс (p = 1)": [
                (c, table[(prog, size, 1, c, True)]["ms"])
                for c in cores
                if (1, c) in splits
            ],
        }
        best = []
        for c in cores:
            options = [
                (table[(prog, size, p, t, True)]["ms"], p, t)
                for p, t in splits
                if p * t == c
            ]
            best.append((c, min(options)))
        series["лучшее разбиение p x t"] = [(c, b[0]) for c, b in best]
        for lab, points in series.items():
            xs, ys = zip(*points)
            axes[0, col].plot(xs, ys, "o-", label=lab)
            axes[1, col].plot(xs, [base / y / x for x, y in points], "o-", label=lab)
        for c, (ms, p, t) in best:
            axes[0, col].annotate(
                f"{p}x{t}",
                (c, ms),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=7,
            )
        axes[0, col].set_title(label, fontsize=10)
        axes[0, col].set_ylabel("мс на итерацию" if prog == "cg" else "мс на A x")
        axes[0, col].set_ylim(bottom=0)
        axes[1, col].set_ylabel("эффективность E = S / (p t)")
        axes[1, col].set_ylim(0, 1.3)
        for ax in axes[:, col]:
            ax.set_xlabel("логических процессоров p x t")
            ax.set_xticks(cores)
            ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=130)
    plt.close(fig)


def splits_plot(table):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    splits = sorted({(p, t) for (pr, s, p, t, pin) in table if pr == "cg" and pin})
    for ax, (size, label) in zip(axes, CG.items()):
        for c, color in ((6, "C0"), (12, "C1")):
            options = [(p, t) for p, t in splits if p * t == c]
            values = [table[("cg", size, p, t, True)]["ms"] for p, t in options]
            ax.bar(
                [f"{c}: {p}x{t}" for p, t in options],
                values,
                color=color,
                label=f"{c} логических процессоров",
            )
        ax.set_title(label, fontsize=10)
        ax.set_ylabel("мс на итерацию МСГ")
        ax.tick_params(axis="x", rotation=60, labelsize=8)
        ax.grid(alpha=0.3, axis="y")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=8)
    fig.suptitle(
        "МСГ: разбиения p процессов x t потоков при фиксированном числе логических процессоров"
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(OUT / "splits.png", dpi=130)
    plt.close(fig)


def pinning_csv(table):
    rows = []
    for p, t in sorted({(p, t) for (pr, s, p, t, pin) in table if not pin}):
        line = [p, t]
        for prog, sizes in (("matvec", MATVEC), ("cg", CG)):
            for size in sizes:
                line += [
                    f"{table[(prog, size, p, t, False)]['ms']:.4g}",
                    f"{table[(prog, size, p, t, True)]['ms']:.4g}",
                ]
        rows.append(line)
    header = ["p", "t"]
    for prog, sizes in (("matvec", MATVEC), ("cg", CG)):
        for size in sizes:
            header += [f"{prog}_{size}_no_pin_ms", f"{prog}_{size}_pin_ms"]
    write_csv("pinning", header, rows)


def main():
    table = load()
    configs_csv(table)
    pinning_csv(table)
    threads_plot(table)
    configs_plot(
        table,
        "matvec",
        MATVEC,
        "matvec",
        "Умножение матрицы на вектор (C + OpenMP + MS-MPI)",
    )
    configs_plot(
        table, "cg", CG, "cg", "Метод сопряжённых градиентов (C + OpenMP + MS-MPI)"
    )
    splits_plot(table)
    print("Saved to", OUT)


if __name__ == "__main__":
    main()
