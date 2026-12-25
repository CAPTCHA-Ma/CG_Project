"""Fixed-topology point caches in LightWave MDD byte order."""

import struct
from contextlib import contextmanager

import numpy as np


def blender_positions(points):
    """Rotate the Y-up simulation into Blender's Z-up world without mirroring."""
    xyz = np.asarray(points, dtype=np.float32)[:, [0, 2, 1]]
    xyz[:, 1] *= -1
    return xyz


@contextmanager
def mdd_writer(path, frames, vertices, fps):
    """Stream complete frames, keeping only one surface in memory."""
    if min(frames, vertices, fps) <= 0:
        raise ValueError("MDD dimensions and frame rate must be positive")
    # Coalesce writes when many simultaneous caches share a mechanical drive.
    with open(path, "wb", buffering=1024*1024) as stream:
        stream.write(struct.pack(">ii", frames, vertices))
        stream.write((np.arange(frames) / fps).astype(">f4").tobytes())
        count = 0

        def append(points):
            nonlocal count
            data = np.asarray(points, dtype=">f4")
            if count >= frames or data.shape != (vertices, 3) or not np.isfinite(data).all():
                raise ValueError(f"Invalid MDD sample {count} for {path}")
            stream.write(data.tobytes())
            count += 1

        yield append
        if count != frames:
            raise ValueError(f"Expected {frames} frames, wrote {count} for {path}")
