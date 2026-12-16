#!/usr/bin/env python
"""CI smoke checks for Role 1 geometry pipeline.

Checks:
1. requirements.txt is pure ASCII (pip on Windows default GBK/cp936 locale must
   not hit a decode error on comments).
2. The command-line entry ``scripts/preprocess.py --backend tetgen`` runs end to
   end and writes a valid mesh_data.npz (tetgen Python wheel backend).
3. When ``--require-tetgen-cli`` is given (or a ``tetgen`` executable is on
   PATH), the external TetGen command-line executable backend is also smoke
   tested through ``_tetgen_exe``.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def check_requirements_ascii():
    raw = (ROOT / "requirements.txt").read_bytes()
    bad = [(i, b) for i, b in enumerate(raw) if b >= 128]
    if bad:
        line = raw[: bad[0][0]].count(b"\n") + 1
        raise AssertionError(
            f"requirements.txt must be pure ASCII; first non-ASCII byte at line {line}"
        )
    print("[ci_smoke] requirements.txt ASCII check OK")


def check_inverse_identity(data):
    V = np.asarray(data["vertices"], dtype=np.float64)
    T = np.asarray(data["tets"], dtype=np.int64)
    Dm_inv = np.asarray(data["Dm_inv"], dtype=np.float64)
    assert T.shape[0] > 0, "tetrahedral mesh has no tets"
    X = V[T]
    Dm = np.transpose(X[:, 1:4, :] - X[:, 0:1, :], (0, 2, 1))
    residual = np.max(np.abs(np.matmul(Dm, Dm_inv) - np.eye(3)), axis=(1, 2))
    assert float(residual.max()) < 1e-6, f"Dm @ Dm_inv residual too large: {residual.max()}"
    assert np.all(np.asarray(data["W"]) > 0), "non-positive rest volume found"
    print(f"[ci_smoke] mesh_data.npz OK: {V.shape[0]} verts, {T.shape[0]} tets, "
          f"max |Dm@Dm_inv-I|={float(residual.max()):.3g}")


def check_preprocess_cli(tmpdir: Path):
    out = tmpdir / "mesh_data.npz"
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "preprocess.py"),
        "--input", str(ROOT / "assets" / "raw" / "_demo_icosphere.obj"),
        "--output", str(out),
        "--backend", "tetgen",
        "--sdf-resolution", "16",
    ]
    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")
    subprocess.run(cmd, cwd=ROOT, check=True, env=env)
    assert out.is_file(), f"preprocess CLI did not write {out}"
    with np.load(out, allow_pickle=True) as z:
        data = {k: z[k] for k in z.files}
    check_inverse_identity(data)
    print("[ci_smoke] preprocess.py --backend tetgen CLI smoke test OK")


def check_tetgen_executable(require: bool):
    exe = shutil.which("tetgen")
    if exe is None:
        msg = "[ci_smoke] tetgen executable not found on PATH; skipping executable CLI check"
        if require:
            raise AssertionError(msg.replace("; skipping", ""))
        print(msg)
        return
    from src.geometry.io_mesh import load_surface_mesh
    from src.geometry.tetrahedralize import _tetgen_exe

    V, F = load_surface_mesh(str(ROOT / "assets" / "raw" / "_demo_icosphere.obj"))
    Vt, T = _tetgen_exe(V.astype(np.float64), F.astype(np.int64))
    assert T.shape[0] > 0 and Vt.shape[0] > 0
    print(f"[ci_smoke] tetgen executable ({exe}) CLI smoke test OK: "
          f"{Vt.shape[0]} verts, {T.shape[0]} tets")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-tetgen-cli", action="store_true",
                    help="fail if the external tetgen executable is not available")
    ap.add_argument("--exe-only", action="store_true",
                    help="only run the external tetgen executable check")
    args = ap.parse_args()

    if not args.exe_only:
        check_requirements_ascii()
        with tempfile.TemporaryDirectory(prefix="cg_ci_smoke_") as d:
            check_preprocess_cli(Path(d))
    check_tetgen_executable(args.require_tetgen_cli or args.exe_only)


if __name__ == "__main__":
    main()
