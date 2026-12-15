"""Lazy video windows over camera files and losslessly indexed numeric arrays."""

from __future__ import annotations

import os
from pathlib import Path

import h5py
import numpy as np

from .interval import Interval
from .irregular_ts import IrregularTimeSeries


def pack_video(
    group: h5py.Group,
    frames: np.ndarray | h5py.Dataset,
    *,
    binary_values: tuple | None = None,
    block_size: int = 1024,
) -> None:
    """Write a lossless, randomly addressable video to an empty HDF5 group.

    Consecutive bit-identical frames share storage. If given, the two
    binary values must represent every pixel exactly in the source dtype.
    The encoded frames then use one bit per pixel. No color conversion,
    normalization or interpolation is performed.

    Args:
        group: Destination for LazyVideo.from_packed.
        frames: Numeric array with time on axis zero and arbitrary channel layout.
        binary_values: Optional (zero, one) palette, e.g. (-1, 1) for white noise.
        block_size: Maximum number of input frames to read at once.
    """
    if len(group) or block_size < 1:
        raise ValueError("Expected an empty group and a positive block_size.")
    if frames.ndim < 3 or min(frames.shape) < 1 or frames.dtype.kind not in "biuf":
        raise ValueError("Expected a non-empty numeric video with time on axis zero.")
    shape = frames.shape[1:]
    dtype = frames.dtype
    group.attrs["frame_shape"] = shape
    if binary_values is not None:
        palette = np.asarray(binary_values, dtype=dtype)
        if palette.shape != (2,) or palette[0] == palette[1]:
            raise ValueError("Expected two distinct binary values.")
        group.create_dataset("palette", data=palette)
        shape = ((int(np.prod(shape)) + 7) // 8,)
        dtype = np.dtype("u1")
    chunk = max(1, min(len(frames), 2**20 // (int(np.prod(shape)) * dtype.itemsize)))
    pixels = group.create_dataset(
        "pixels",
        shape=(0, *shape),
        maxshape=(None, *shape),
        chunks=(chunk, *shape),
        dtype=dtype,
    )
    index = np.empty(len(frames), dtype=np.int64)
    previous = None
    for start in range(0, len(frames), block_size):
        block = np.ascontiguousarray(frames[start : start + block_size])
        if binary_values is not None:
            bits = block == palette[1]
            # Compare bytes to preserve signed zero and NaN payloads.
            if not np.array_equal(
                np.where(bits, palette[1], palette[0])
                .astype(dtype, copy=False)
                .view("u1"),
                block.view("u1"),
            ):
                raise ValueError("Video cannot be represented by binary_values.")
            block = np.packbits(bits.reshape(len(bits), -1), axis=1)
        raw = block.view("u1").reshape(len(block), -1)
        changed = np.empty(len(block), dtype=bool)
        changed[0] = previous is None or not np.array_equal(previous, raw[0])
        changed[1:] = np.any(raw[1:] != raw[:-1], axis=1)
        previous = raw[-1].copy()
        offset = len(pixels)
        index[start : start + len(block)] = offset - 1 + np.cumsum(changed)
        if changed.any():
            pixels.resize(offset + int(changed.sum()), axis=0)
            pixels[offset:] = block[changed]
    group.create_dataset("index", data=index)


class _Packed:
    def __init__(self, group, preload):
        self.shape = tuple(group.attrs["frame_shape"])
        self.index = group["index"][:]
        self.pixels = group["pixels"]
        if (
            self.index.ndim != 1
            or self.index.dtype.kind != "i"
            or not len(self.index)
            or self.index[0] != 0
            or self.index[-1] != len(self.pixels) - 1
            or not np.isin(np.diff(self.index), [0, 1]).all()
        ):
            raise ValueError("Invalid packed frame index.")
        self.palette = group["palette"][:] if "palette" in group else None
        if len(self.shape) < 2 or min(self.shape) <= 0:
            raise ValueError("Invalid packed frame shape.")
        if self.palette is None:
            if self.pixels.shape[1:] != self.shape:
                raise ValueError("Pixel dimensions do not match frame shape.")
        else:
            width = (int(np.prod(self.shape)) + 7) // 8
            if (
                self.palette.shape != (2,)
                or self.palette.dtype.kind not in "biuf"
                or self.pixels.shape[1:] != (width,)
                or self.pixels.dtype != np.uint8
            ):
                raise ValueError("Invalid packed binary video.")
            # One table lookup expands a whole byte. Treat each group of eight
            # pixels as a single record, preserving dtype and byte order.
            bits = np.unpackbits(np.arange(256, dtype="u1")[:, None], axis=1)
            self.table = (
                self.palette[bits].view(f"V{8 * self.palette.itemsize}").ravel()
            )
        if preload:
            self.pixels = self.pixels[:]

    def __deepcopy__(self, memo):
        # Time and mask selections can share the immutable frame store.
        return self

    def read(self, indices):
        ids = self.index[indices]
        if not len(ids):
            dtype = self.pixels.dtype if self.palette is None else self.palette.dtype
            return np.empty((0, *self.shape), dtype=dtype)
        if isinstance(self.pixels, np.ndarray):
            block = self.pixels[ids]
        elif ids[-1] - ids[0] < len(ids) and np.all(np.diff(ids) >= 0):
            # One HDF5 read per dense window, including repeated frames.
            block = self.pixels[ids[0] : ids[-1] + 1][ids - ids[0]]
        else:
            distinct, inverse = np.unique(ids, return_inverse=True)
            block = self.pixels[distinct][inverse]
        if self.palette is None:
            return block
        values = self.table[block].view(self.palette.dtype)
        return values[:, : int(np.prod(self.shape))].reshape(len(ids), *self.shape)


class _Capture:
    def __init__(self, path, resize, colorspace, channel_format, cache_frames):
        self.cache_frames = cache_frames
        self.cache = {}
        self.path = str(Path(path).resolve())
        self.resize = resize
        self.gray = colorspace == "G"
        self.channels_first = channel_format == "NCHW"
        self.capture = None
        self.pid = None
        self._open()

    def __deepcopy__(self, memo):
        return self

    def __getstate__(self):
        # Spawned DataLoader workers must not pickle the native decoder.
        return {**vars(self), "capture": None, "pid": None, "cache": {}}

    def _open(self):
        try:
            import cv2
        except ImportError as exc:
            raise ImportError(
                "Install torch_brain[video] to read video files."
            ) from exc

        self.capture = cv2.VideoCapture(self.path)
        if not self.capture.isOpened():
            self.close()
            raise OSError(f"Could not open video {self.path}")
        self.cache.clear()
        self.pid = os.getpid()
        self.position = 0
        self.length = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))
        h, w = self.resize or (
            int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        )
        c = 1 if self.gray else 3
        self.shape = (c, h, w) if self.channels_first else (h, w, c)

    def close(self):
        self.cache.clear()
        if self.capture is not None:
            self.capture.release()
            self.capture = None

    def read(self, indices):
        import cv2

        if self.capture is None or self.pid != os.getpid():
            self._open()
        assert self.capture is not None
        out = np.empty((len(indices), *self.shape), dtype=np.uint8)
        try:
            for dest, index in zip(out, indices, strict=True):
                if index in self.cache:
                    dest[:] = self.cache[index]
                    continue
                # Adjacent windows continue decoding instead of seeking back
                # to a keyframe on every call.
                if index != self.position and not self.capture.set(
                    cv2.CAP_PROP_POS_FRAMES, int(index)
                ):
                    raise OSError(f"Cannot seek to frame {index} in {self.path}")
                ok, frame = self.capture.read()
                if not ok:
                    raise OSError(f"Cannot decode frame {index} in {self.path}")
                self.position = int(index) + 1
                if self.resize:
                    frame = cv2.resize(frame, self.resize[::-1])
                target = dest.transpose(1, 2, 0) if self.channels_first else dest
                if self.gray:
                    cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY, dst=target[..., 0])
                else:
                    target[:] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if self.cache_frames and len(indices):
                # Copy tails so neither caller mutations nor a tiny cache
                # can keep the whole returned array alive.
                n = self.cache_frames
                self.cache = {
                    i: frame.copy()
                    for i, frame in zip(indices[-n:], out[-n:], strict=True)
                }
        except Exception:
            self.close()
            raise
        return out


class LazyVideo(IrregularTimeSeries):
    """Timestamped video with deferred frame decoding.

    Use as a modality in a Data object or call slice(start, end). Time
    selections follow IrregularTimeSeries semantics. Each selection returns
    an IrregularTimeSeries containing timestamps, original frame_indices
    and decoded frames. For fixed-rate training, read_frames uses exact integer
    offsets and skips construction of the time series.

    Args:
        timestamps: Sorted finite camera times, one per decoded frame.
        video_file: Path to an OpenCV-readable file with a known frame count.
        resize: Optional (height, width).
        colorspace: "RGB" or "G" (single-channel grayscale).
        channel_format: "NCHW" or "NHWC".
        cache_frames: Reuse up to this many trailing frames across overlapping windows.

    Use one reader per thread. Spawned workers reopen their own decoder.
    Use a context manager to release it promptly. Accurate random seeks depend
    on the container and codec. For exact numerical stimuli use from_packed.
    """

    _source: _Packed | _Capture

    def __init__(
        self,
        timestamps,
        video_file,
        resize=None,
        colorspace="RGB",
        channel_format="NCHW",
        *,
        cache_frames: int = 0,
    ):
        if not isinstance(cache_frames, int) or cache_frames < 0:
            raise ValueError("cache_frames must be a nonnegative integer.")
        if resize is not None and not (
            isinstance(resize, tuple)
            and len(resize) == 2
            and all(type(n) is int and n > 0 for n in resize)
        ):
            raise ValueError("resize must be a positive (height, width) tuple.")
        if colorspace not in ("RGB", "G") or channel_format not in ("NCHW", "NHWC"):
            raise ValueError("Expected RGB or G and NCHW or NHWC.")
        self._source = _Capture(
            video_file, resize, colorspace, channel_format, cache_frames
        )
        try:
            self._initialize(timestamps, self._source.length)
        except Exception:
            self.close()
            raise

    def _initialize(self, timestamps, length):
        times = np.asarray(timestamps, dtype=np.float64)
        if (
            times.ndim != 1
            or not len(times)
            or not np.isfinite(times).all()
            or np.any(np.diff(times) < 0)
        ):
            raise ValueError("Expected non-empty sorted finite timestamps.")
        if len(times) != length:
            raise RuntimeError(
                f"Video frames ({length}) do not match timestamps ({len(times)})."
            )
        # A half-open slice over the inferred domain must include the last frame.
        domain = Interval(times[0], np.nextafter(times[-1], np.inf))
        super().__init__(
            timestamps=times, frame_indices=np.arange(length), domain=domain
        )

    @classmethod
    def from_packed(cls, timestamps, group: h5py.Group, *, preload: bool = False):
        """Read a group written by pack_video without OpenCV.

        Keep the caller-owned file open during use, or preload the compact
        frame store into RAM. Both modes expand only requested windows and
        retain the input dtype and channel layout.
        """
        obj = cls.__new__(cls)
        source = _Packed(group, preload)
        obj._source = source
        obj._initialize(timestamps, len(source.index))
        return obj

    def read_frames(self, start: int, end: int, *, copy: bool = True) -> np.ndarray:
        """Decode [start, end) by integer frame number, without temporal metadata.

        With copy=False, a contiguous unencoded window may share memory with
        the preloaded video. Do not modify the result in that case.
        """
        if not 0 <= start <= end <= len(self):
            raise IndexError("Frame window outside video.")
        source = self._source
        indices = self.frame_indices[start:end]
        if (
            not copy
            and isinstance(source, _Packed)
            and source.palette is None
            and isinstance(source.pixels, np.ndarray)
            and len(indices)
        ):
            # An index can only stay constant or advance by one per frame.
            first, last = source.index[indices[0]], source.index[indices[-1]]
            if last - first == len(indices) - 1 and (
                len(indices) == 1 or np.all(np.diff(indices) == 1)
            ):
                return source.pixels[first : last + 1]
        return source.read(indices)

    def _decode(self, selection):
        frames = self._source.read(selection.frame_indices)
        if self is selection:
            self.close()
        selection.__class__ = IrregularTimeSeries
        selection.__dict__.pop("_source", None)
        selection.frames = frames
        return selection

    def slice(self, start: float, end: float, reset_origin: bool = True):
        """Decode the half-open time window, resetting timestamps by default."""
        return self._decode(super().slice(start, end, reset_origin))

    def select_by_mask(self, mask):
        """Decode only selected frames, in temporal order."""
        return self._decode(super().select_by_mask(mask))

    def to_hdf5(self, file):
        raise NotImplementedError("Materialize or slice the video before saving it.")

    def materialize(self):
        """Decode the entire movie in place and detach the reader."""
        return self._decode(self)

    def close(self):
        """Release OpenCV resources. Packed HDF5 files belong to the caller."""
        if isinstance(self._source, _Capture):
            self._source.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        if isinstance(self, LazyVideo):
            self.close()
