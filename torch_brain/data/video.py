"""Lazy video windows over camera files and losslessly indexed numeric arrays."""

from __future__ import annotations

import os
from pathlib import Path

import h5py
import numpy as np

from .interval import Interval
from .irregular_ts import IrregularTimeSeries
from .packed_array import PackedArray
from .typing import ArrayLike


class _Capture:
    def __init__(
        self,
        path: str | Path,
        resize: tuple[int, int] | None,
        colorspace: str,
        channel_format: str,
        cache_frames: int,
    ) -> None:
        self.cache_frames = cache_frames
        self.cache = {}
        self.path = str(Path(path).resolve())
        self.resize = resize
        self.gray = colorspace == "G"
        self.channels_first = channel_format == "NCHW"
        self.capture = None
        self.pid = None
        self._open()

    def __deepcopy__(self, memo: dict) -> _Capture:
        return self

    def __getstate__(self) -> dict:
        # Spawned DataLoader workers must not pickle the native decoder.
        return {**vars(self), "capture": None, "pid": None, "cache": {}}

    def _open(self) -> None:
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

    def close(self) -> None:
        self.cache.clear()
        if self.capture is not None:
            self.capture.release()
            self.capture = None

    def read(self, indices: np.ndarray) -> np.ndarray:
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

    _source: PackedArray | _Capture

    def __init__(
        self,
        timestamps: ArrayLike,
        video_file: str | Path,
        resize: tuple[int, int] | None = None,
        colorspace: str = "RGB",
        channel_format: str = "NCHW",
        *,
        cache_frames: int = 0,
    ) -> None:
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

    def _initialize(self, timestamps: ArrayLike, length: int) -> None:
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
    def from_packed(
        cls, timestamps: ArrayLike, group: h5py.Group, *, preload: bool = False
    ) -> LazyVideo:
        """Read a group written by pack_array without OpenCV.

        Keep the caller-owned file open during use, or preload the compact
        frame store into RAM. Both modes expand only requested windows and
        retain the input dtype and channel layout.

        Args:
            timestamps: Sorted timestamps in seconds, one per frame.
            group: HDF5 group written by pack_array.
            preload: Load the encoded array into memory. Defaults to False.
        """
        obj = cls.__new__(cls)
        source = PackedArray(group, preload=preload)
        if source.ndim < 3:
            raise ValueError("Video requires at least two spatial dimensions.")
        obj._source = source
        obj._initialize(timestamps, len(source))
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
        if isinstance(source, PackedArray):
            return np.asarray(source.read(indices, copy=copy))
        return source.read(indices)

    def _decode(self, selection: LazyVideo) -> IrregularTimeSeries:
        frames = self._source.read(selection.frame_indices)
        if self is selection:
            self.close()
        selection.__class__ = IrregularTimeSeries
        selection.__dict__.pop("_source", None)
        selection.frames = frames
        return selection

    def slice(
        self, start: float, end: float, reset_origin: bool = True
    ) -> IrregularTimeSeries:
        """Decode the half-open time window in seconds.

        Args:
            start: Inclusive start time.
            end: Exclusive end time.
            reset_origin: Subtract start from returned timestamps by default.
        """
        return self._decode(super().slice(start, end, reset_origin))

    def select_by_mask(self, mask: ArrayLike) -> IrregularTimeSeries:
        """Decode the frames selected by a boolean mask in temporal order."""
        return self._decode(super().select_by_mask(mask))

    def to_hdf5(self, file: h5py.Group) -> None:
        """Saving a lazy reader directly is unsupported. Decode a clip first."""
        raise NotImplementedError("Materialize or slice the video before saving it.")

    def materialize(self) -> IrregularTimeSeries:
        """Decode the entire movie in place and detach the reader."""
        return self._decode(self)

    def close(self) -> None:
        """Release OpenCV resources. Packed HDF5 files belong to the caller."""
        if isinstance(self._source, _Capture):
            self._source.close()

    def __enter__(self) -> LazyVideo:
        return self

    def __exit__(self, *args: object) -> None:
        if isinstance(self, LazyVideo):
            self.close()
