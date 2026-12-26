"""Pack a sequence of finished RGB PNGs into H.264 without a second AgX transform."""

import argparse
from pathlib import Path
import struct
import sys

import bpy


def encode(folder, target, preview, count):
    width, height, fps, step = (960, 540, 10, 3) if preview else (3840, 2160, 30, 1)
    if target.exists():
        raise FileExistsError(target)
    if not 1 <= count <= 1260 // step:
        raise ValueError("Invalid number of frames")
    paths = [folder/f"C_{1 + step*i:04}.png" for i in range(count)]
    for path in paths:
        with path.open("rb") as stream:
            header = stream.read(24)
            stream.seek(-12, 2)
            if (header[:8] != b"\x89PNG\r\n\x1a\n" or header[16:] != struct.pack(">II", width, height)
                    or stream.read() != bytes.fromhex("0000000049454e44ae426082")):
                raise ValueError(f"Bad PNG: {path}")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    r = scene.render
    r.resolution_x, r.resolution_y, r.resolution_percentage = width, height, 100
    r.fps, r.fps_base = fps, 1
    scene.frame_start, scene.frame_end = 1, count
    scene.view_settings.view_transform = "Standard"
    strips = scene.sequence_editor_create().strips
    strip = strips.new_image("Rendered frames", str(paths[0]), 1, 1)
    for p in paths[1:]:
        strip.elements.append(p.name)
    strip.frame_final_duration = count
    r.image_settings.file_format = "FFMPEG"
    r.ffmpeg.format, r.ffmpeg.codec = "MPEG4", "H264"
    r.ffmpeg.constant_rate_factor = "HIGH" if preview else "PERC_LOSSLESS"
    r.ffmpeg.ffmpeg_preset = "GOOD"
    r.ffmpeg.gopsize = fps
    temp = target.with_suffix(".partial.mp4")
    r.filepath = str(temp)
    bpy.ops.render.render(animation=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = fps
    video = scene.sequence_editor_create().strips.new_movie("Check output", str(temp), 1, 1)
    if (video.frame_duration != count or abs(video.fps - fps) > .01 or
            (video.elements[0].orig_width, video.elements[0].orig_height) != (width, height)):
        raise ValueError(f"Unexpected video dimensions or timing: {video.frame_duration} @ {video.fps}")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    temp.rename(target)
    print(f"Verified {target.name}: {width}x{height}, {count} frames at {fps} fps", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--count", type=int)
    args = parser.parse_args(sys.argv[sys.argv.index("--")+1:])
    encode(args.folder.resolve(), args.output.resolve(), args.preview,
           args.count or (420 if args.preview else 1260))
