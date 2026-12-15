"""Measure sequential and overlapping windows with no external data.

Run from the checkout with PYTHONPATH=. python scripts/benchmarks/bench_video.py.
Requires OpenCV with FFV1. Source arrays are checked byte for
byte outside timing. The OS may cache files, especially in the second pass.
"""

import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from torch_brain.data import LazyVideo


def measure(label, source, windows, read):
    trials = []
    for _ in range(3):
        elapsed = 0.0
        for start, end in windows:
            before = perf_counter()
            result = read(start, end)
            elapsed += perf_counter() - before
            if (
                result.dtype != source.dtype
                or result.shape != source[start:end].shape
                or result.tobytes() != source[start:end].tobytes()
            ):
                raise ValueError(f"{label} changed frames in [{start}, {end})")
        trials.append(len(windows) / elapsed)
    print(f"{label:<35} {median(trials):>9.1f} windows/s")


def benchmark_camera(root, rng):
    import cv2

    frames = rng.integers(256, size=(2048, 80, 90, 3), dtype=np.uint8)
    path = root / "camera.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"FFV1"), 60, (90, 80))
    if not writer.isOpened():
        raise OSError("This OpenCV build cannot write FFV1.")
    try:
        for frame in frames:
            writer.write(frame[:, :, ::-1])
    finally:
        writer.release()
    for stride in [64, 16]:
        windows = [(i, i + 64) for i in range(0, 32 * stride, stride)]
        for cache in sorted({0, 64 - stride}):
            with LazyVideo(
                np.arange(len(frames)) / 60,
                path,
                channel_format="NHWC",
                cache_frames=cache,
            ) as video:
                measure(
                    f"camera / stride={stride} cache={cache}",
                    frames,
                    windows,
                    video.read_frames,
                )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        benchmark_camera(Path(directory), np.random.default_rng(42))
