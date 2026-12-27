"""Run VBD and Blender in separate processes so the solver releases the GPU first."""

import argparse
from datetime import datetime
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blender", type=Path, help="path to the Blender executable")
    parser.add_argument("--backend", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/material_drop.json")
    parser.add_argument("--output", type=Path, help="empty directory, defaults to a new timestamped shot")
    parser.add_argument("--hd", action="store_true", help="also render the 1080p MP4")
    args = parser.parse_args()
    exe = args.blender or shutil.which("blender") or ROOT / "build/blender-4.5.9-windows-x64/blender.exe"
    if not Path(exe).is_file():
        parser.error("Blender missing. Pass --blender with the path to the executable.")
    folder = (args.output or ROOT / "outputs" / datetime.now().strftime("drop_%Y%m%d_%H%M%S")).resolve()
    subprocess.run([sys.executable, "-m", "scripts.simulate_scene", "--config", args.config.resolve(),
                    "--output", folder, "--backend", args.backend], cwd=ROOT, check=True)
    blender = [Path(exe).resolve(), "--background", "--factory-startup", "--python-exit-code", "1"]
    subprocess.run([*blender, "--python", "render/blender/build_scene.py", "--",
                    folder / "scene.json", "--preview"], cwd=ROOT, check=True)
    if args.hd:
        subprocess.run([*blender, folder / "scene.blend", "--python", "render/blender/render_video.py"],
                       cwd=ROOT, check=True)
    print(f"Shot saved in {folder}")


if __name__ == "__main__":
    main()
