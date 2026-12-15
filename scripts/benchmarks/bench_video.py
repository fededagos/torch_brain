"""Measure exact random windows with no external data.

Run from the checkout with PYTHONPATH=. python scripts/benchmarks/bench_video.py.
Use --camera to include OpenCV and FFV1. Source arrays are checked byte for
byte outside timing. The OS may cache files, especially in the second pass.
"""

import argparse
import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter

import h5py
import numpy as np

from torch_brain.data import LazyVideo, pack_array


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


def benchmark_numeric(root, rng, windows, binary):
    label = "binary" if binary else "repeated"
    if binary:
        frames = rng.integers(2, size=(2048, 80, 90), dtype=np.int8) * 2 - 1
    else:
        frames = np.repeat(rng.random((512, 80, 90)).astype(np.float16), 4, axis=0)
    with h5py.File(root / "stimulus.h5", "w") as store:
        store.create_dataset(
            "raw",
            data=frames,
            chunks=(32, 80, 90),
            compression="gzip",
            compression_opts=1,
        )
        pack_array(
            store.create_group("packed"),
            frames,
            binary_values=(-1, 1) if binary else None,
        )
    with h5py.File(root / "stimulus.h5", "r") as store:
        raw = store["raw"]
        measure(label + " / gzip", frames, windows, lambda a, b: raw[a:b])
        for preload in [False, True]:
            video = LazyVideo.from_packed(
                np.arange(len(frames)) / 60, store["packed"], preload=preload
            )
            measure(
                f"{label} / packed preload={preload}",
                frames,
                windows,
                video.read_frames,
            )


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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", action="store_true")
    args = parser.parse_args()
    rng = np.random.default_rng(42)
    windows = [(i, i + 128) for i in rng.integers(0, 1921, size=32)]
    with tempfile.TemporaryDirectory() as directory:
        for binary in [True, False]:
            benchmark_numeric(Path(directory), rng, windows, binary)
        if args.camera:
            benchmark_camera(Path(directory), rng)
