"""Lossless storage for repeated or two-valued time series."""

from __future__ import annotations

import h5py
import numpy as np
from numpy.typing import ArrayLike


def pack_array(
    group: h5py.Group,
    samples: np.ndarray | h5py.Dataset,
    *,
    binary_values: tuple | None = None,
    block_size: int = 1024,
) -> None:
    """Write a lossless, randomly addressable array to an empty HDF5 group.

    Consecutive bit-identical samples share storage. If given, the two
    binary values must represent every element exactly in the source dtype.
    The encoded samples then use one bit per element. No color conversion,
    normalization or interpolation is performed.

    Args:
        group: Destination for PackedArray.
        samples: Numeric array with time on axis zero and arbitrary channel layout.
        binary_values: Optional (zero, one) palette, e.g. (-1, 1) for white noise.
        block_size: Maximum number of input samples to read at once.
    """
    if len(group) or block_size < 1:
        raise ValueError("Expected an empty group and a positive block_size.")
    if samples.ndim < 1 or min(samples.shape) < 1 or samples.dtype.kind not in "biuf":
        raise ValueError("Expected a non-empty numeric array with time on axis zero.")
    shape = samples.shape[1:]
    dtype = samples.dtype
    group.attrs["sample_shape"] = np.asarray(shape, dtype=np.int64)
    if binary_values is not None:
        palette = np.asarray(binary_values, dtype=dtype)
        if palette.shape != (2,) or palette[0] == palette[1]:
            raise ValueError("Expected two distinct binary values.")
        group.create_dataset("palette", data=palette)
        shape = ((int(np.prod(shape)) + 7) // 8,)
        dtype = np.dtype("u1")
    chunk = max(1, min(len(samples), 2**20 // (int(np.prod(shape)) * dtype.itemsize)))
    values = group.create_dataset(
        "values",
        shape=(0, *shape),
        maxshape=(None, *shape),
        chunks=(chunk, *shape),
        dtype=dtype,
    )
    index = np.empty(len(samples), dtype=np.int64)
    previous = None
    for start in range(0, len(samples), block_size):
        block = np.ascontiguousarray(samples[start : start + block_size])
        if binary_values is not None:
            bits = block == palette[1]
            # Compare bytes to preserve signed zero and NaN payloads.
            if not np.array_equal(
                np.where(bits, palette[1], palette[0])
                .astype(block.dtype, copy=False)
                .view("u1"),
                block.view("u1"),
            ):
                raise ValueError("Input cannot be represented by binary_values.")
            block = np.packbits(bits.reshape(len(bits), -1), axis=1)
        raw = block.view("u1").reshape(len(block), -1)
        changed = np.empty(len(block), dtype=bool)
        changed[0] = previous is None or not np.array_equal(previous, raw[0])
        changed[1:] = np.any(raw[1:] != raw[:-1], axis=1)
        previous = raw[-1].copy()
        offset = len(values)
        index[start : start + len(block)] = offset - 1 + np.cumsum(changed)
        if changed.any():
            values.resize(offset + int(changed.sum()), axis=0)
            values[offset:] = block[changed]
    group.create_dataset("index", data=index)


class PackedArray:
    """Random access to a time-major numeric array written by :func:`pack_array`.

    The integer index is always in memory. By default the caller must keep
    the HDF5 file open. With preload=True the encoded samples are loaded
    once and the file can be closed. Only requested samples are expanded.
    Index the first axis with an integer, slice, mask or 1D integer array.

    Args:
        group: HDF5 group written by pack_array.
        preload: Load encoded values into memory. Defaults to False.
    """

    def __init__(self, group: h5py.Group, *, preload: bool = False) -> None:
        self._sample_shape = tuple(group.attrs["sample_shape"])
        self._index = group["index"][:]
        self._values = group["values"]
        if (
            self._index.ndim != 1
            or self._index.dtype.kind != "i"
            or not len(self._index)
            or self._index[0] != 0
            or self._index[-1] != len(self._values) - 1
            or not np.isin(np.diff(self._index), [0, 1]).all()
        ):
            raise ValueError("Invalid packed sample index.")
        self._palette = group["palette"][:] if "palette" in group else None
        if (
            any(n <= 0 for n in self._sample_shape)
            or self._values.dtype.kind not in "biuf"
        ):
            raise ValueError("Invalid packed sample shape.")
        if self._palette is None:
            if self._values.shape[1:] != self._sample_shape:
                raise ValueError("Sample dimensions do not match sample shape.")
        else:
            width = (int(np.prod(self._sample_shape)) + 7) // 8
            if (
                self._palette.shape != (2,)
                or self._palette.dtype.kind not in "biuf"
                or self._values.shape[1:] != (width,)
                or self._values.dtype != np.uint8
            ):
                raise ValueError("Invalid packed binary array.")
            # One table lookup expands a whole byte. Treat each group of eight
            # values as a single record, preserving dtype and byte order.
            bits = np.unpackbits(np.arange(256, dtype="u1")[:, None], axis=1)
            self._table = (
                self._palette[bits].view(f"V{8 * self._palette.itemsize}").ravel()
            )
        if preload:
            self._values = self._values[:]

    def __deepcopy__(self, memo: dict) -> PackedArray:
        # Time and mask selections can share the immutable sample store.
        return self

    def __len__(self) -> int:
        return len(self._index)

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape after expansion, with time first."""
        return (len(self), *self._sample_shape)

    @property
    def dtype(self) -> np.dtype:
        """Original numeric element type."""
        return self._values.dtype if self._palette is None else self._palette.dtype

    @property
    def ndim(self) -> int:
        """Number of axes, including time."""
        return len(self.shape)

    def to_runs(self) -> tuple[np.ndarray, np.ndarray]:
        """Return one sample per consecutive run and a time-to-run index.

        Indexing the samples by the returned index reconstructs the original
        array. For example, a tensor loader can gather the samples for a
        whole batch without first expanding each window separately.

        Both arrays are independent of the store. Binary samples are decoded
        once per run. Use the default disk-backed reader to avoid retaining
        an additional in-memory copy of the encoded samples.
        """
        values = self._values
        block = values.copy() if isinstance(values, np.ndarray) else values[:]
        return self._decode(block), self._index.copy()

    def __getitem__(self, indices: ArrayLike | slice) -> np.ndarray | np.generic:
        return self.read(indices)

    def read(
        self, indices: ArrayLike | slice, *, copy: bool = True
    ) -> np.ndarray | np.generic:
        """Read a selection along the first axis.

        Args:
            indices: Integer, slice, boolean mask or one-dimensional indices.
            copy: Return independent data by default. If False, contiguous
                preloaded samples may share a read-only view of the store.
        """

        ids = self._index[indices]
        if np.ndim(ids) == 0:
            return np.asarray(self.read([indices], copy=copy))[0]
        if ids.ndim != 1:
            raise IndexError("Expected a single time axis.")
        if not len(ids):
            return np.empty((0, *self._sample_shape), dtype=self.dtype)
        if isinstance(self._values, np.ndarray):
            if not copy and self._palette is None and np.all(np.diff(ids) == 1):
                view = self._values[ids[0] : ids[-1] + 1]
                view.flags.writeable = False
                return view
            block = self._values[ids]
        elif ids[-1] - ids[0] < len(ids) and np.all(np.diff(ids) >= 0):
            # One HDF5 read per dense window, including repeated samples.
            block = self._values[ids[0] : ids[-1] + 1][ids - ids[0]]
        else:
            distinct, inverse = np.unique(ids, return_inverse=True)
            block = self._values[distinct][inverse]
        return self._decode(block)

    def _decode(self, block: np.ndarray) -> np.ndarray:
        if self._palette is None:
            return block
        values = self._table[block].view(self._palette.dtype)
        return values[:, : int(np.prod(self._sample_shape))].reshape(
            len(block), *self._sample_shape
        )
