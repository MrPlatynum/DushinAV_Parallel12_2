"""Запуск программ части 2 через mpiexec с заданным числом процессов, потоков и привязкой."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MSMPI = (
    Path(os.environ.get("MSMPI_BIN", r"C:\Program Files\Microsoft MPI\Bin"))
    / "mpiexec.exe"
)


def mpiexec():
    path = os.environ.get("MPIEXEC")
    if path:
        return path
    # В PATH может стоять mpiexec из другой реализации (например, Intel MPI из ЛР1–11), а программы собраны с MS-MPI.
    if sys.platform == "win32" and MSMPI.exists():
        return str(MSMPI)
    found = shutil.which("mpiexec")
    if found is None:
        sys.exit("mpiexec не найден: установите MS-MPI или задайте переменную MPIEXEC")
    return found


def binary(name):
    return str(ROOT / "bin" / (name + (".exe" if sys.platform == "win32" else "")))


def _env(t, pin):
    env = dict(os.environ, OMP_NUM_THREADS=str(t))
    env.pop("PIN_DOMAIN", None)
    if pin:
        env["PIN_DOMAIN"] = "omp"
    return env


def run(name, p, t, pin=True, args=(), timeout=600):
    cmd = [mpiexec(), "-n", str(p), binary(name), *map(str, args), "--json"]
    out = subprocess.run(
        cmd, capture_output=True, text=True, env=_env(t, pin), timeout=timeout
    )
    if out.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed:\n{out.stdout}\n{out.stderr}")
    return json.loads(out.stdout.strip().splitlines()[-1])


def run_text(name, p, t, pin=True, args=()):
    cmd = [mpiexec(), "-n", str(p), binary(name), *map(str, args)]
    return subprocess.run(
        cmd, capture_output=True, text=True, env=_env(t, pin), timeout=300
    ).stdout
