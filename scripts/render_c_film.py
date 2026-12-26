"""Resumable 4K Cycles render and H.264 assembly of the saved C-group pour."""

import argparse
from contextlib import contextmanager
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import time


@contextmanager
def exclusive(path):
    with path.open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def render(blender, shot, scripts):
    folder = shot.parent / "film"
    folder.mkdir(exist_ok=True)
    frames = folder / "4k"
    frames.mkdir(exist_ok=True)
    temp = folder / "temp"
    temp.mkdir(exist_ok=True)
    output = folder / "C_4K.mp4"
    env = dict(os.environ, TEMP=str(temp), TMP=str(temp), TMPDIR=str(temp))
    base = [str(blender), "-b", "--factory-startup", "--python-exit-code", "1"]
    with exclusive(folder / "render.lock"):
        start = time.monotonic()
        completed = 0

        def report(message):
            nonlocal completed
            while completed < 1260 and (frames/f"C_{completed+1:04}.png").exists():
                completed += 1
            now = datetime.now().isoformat(timespec="seconds")
            data = dict(time=now, status=message, completed=completed, total=1260, pid=os.getpid())
            (folder/"progress.json").write_text(json.dumps(data, indent=2), encoding="utf8")
            text = (f"C 组  3840 × 2160  ·  30 fps  ·  42 秒\n{message}\n"
                    f"已完成 {completed} / 1260 帧（{completed/12.6:.1f}%）\n"
                    f"更新于 {now}\n成片位置 {output}\n")
            for _ in range(3):
                try:
                    (folder/"progress.txt").write_text(text, encoding="utf-8-sig")
                    break
                except PermissionError:
                    time.sleep(.2)
            print(now, completed, message, flush=True)

        def run(args, log):
            with (folder/log).open("w", encoding="utf8") as stream:
                proc = subprocess.Popen(base+args, stdout=stream, stderr=subprocess.STDOUT,
                                        env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                last = completed
                while proc.poll() is None:
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        if (frames/f"C_{last+1:04}.png").exists():
                            report("正在渲染")
                            last = completed
                return proc.returncode

        report("检查已有帧")
        if output.exists():
            report("成片已存在")
            return
        if not shot.is_file() or not blender.is_file():
            raise FileNotFoundError("Missing Blender or source project")
        # Restart Blender regularly to bound persistent GPU and host allocations.
        while completed < 1260:
            if (folder/"PAUSE").exists():
                report("已暂停")
                return
            if shutil.disk_usage(folder).free < 6 * 1024**3:
                report("空间不足，已暂停")
                return
            first = completed + 1
            last = min(1260, first + 89)
            report(f"渲染第 {first} 至 {last} 帧")
            for attempt in range(3):
                if (folder/"PAUSE").exists():
                    report("已暂停")
                    return
                log = f"render_{first:04}_{attempt}.log"
                code = run([str(shot), "-P", str(scripts/"render_take.py"), "--", str(frames),
                            "--first", str(first), "--last", str(last)], log)
                report("检查分段")
                if completed >= last:
                    break
                if (folder/"PAUSE").exists():
                    report("已暂停")
                    return
                report(f"分段未完成，返回值 {code}，请查看 {log}")
                time.sleep(5)
            else:
                raise RuntimeError("Failed after three attempts")
        report("正在合成并校验 MP4")
        result = run(["-P", str(scripts/"encode_take.py"), "--", str(frames), str(output)], "encode.log")
        if result or not output.exists():
            report("合成失败，原帧已保留，请查看 encode.log")
            raise RuntimeError("Encoding failed")
        report("已完成并校验")
        print("Elapsed seconds", time.monotonic()-start, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shot", type=Path)
    parser.add_argument("--blender", required=True, type=Path)
    parser.add_argument("--scripts", type=Path,
                        default=Path(__file__).resolve().parents[1]/"render"/"blender")
    args = parser.parse_args()
    render(args.blender.resolve(), args.shot.resolve(), args.scripts.resolve())
