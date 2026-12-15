Timestamped video
=================

Use :class:`~torch_brain.data.LazyVideo` when you need camera frames
for just one training window at a time. This interface builds on
`TemporalData PR 51 <https://github.com/neuro-galaxy/temporaldata/pull/51>`_.
The original proposal was developed by Team PixelPeople (@themattinthehatt).
This implementation accepts a sorted array of acquisition timestamps in seconds. Repeated
timestamps are allowed. The start of a window is inclusive and its end is
exclusive. A time slice returns an :class:`~torch_brain.data.IrregularTimeSeries`
with timestamps, original frame indices and decoded frames.

Camera files
------------

Install the optional OpenCV dependency with ``pip install 'torch_brain[video]'``.
Use one reader per thread and open the file in a context manager.

.. code-block:: python

    import numpy as np
    from torch_brain.data import Data, LazyVideo

    times = np.load("camera_timestamps.npy")
    with LazyVideo(times, "camera.avi", resize=(120, 160), cache_frames=8) as camera:
        recording = Data(camera=camera, domain="auto")
        clip = recording.slice(2.0, 3.0).camera
        print(clip.frames.shape)  # (time, 3, 120, 160)
        print(clip.timestamps)    # relative to 2.0 seconds
        first = camera.read_frames(0, 10)  # exact integer offsets

Set ``channel_format="NHWC"`` for channels last and ``colorspace="G"`` for
a single grayscale channel. Both outputs use unsigned 8-bit pixels. The
resize argument is (height, width). The reader reuses decoder position
for consecutive windows. For overlapping windows, set ``cache_frames`` to
the number of shared frames. It defaults to zero. A larger cache increases
memory use and copying. Random seeks depend on codec and container support.
Use a constant frame count known to OpenCV. A failed seek or read raises an
exception. Spawned workers reopen the decoder on first use.

The lazy reader is a runtime object. To save a decoded clip using
``Data.save``, slice the recording first. Calling ``materialize()`` on the
entire reader decodes all frames in memory and turns it into an ordinary
irregular time series. This can require much more RAM than the compressed video file.

Lossless numeric arrays
-----------------------

For a numeric stimulus with repeated samples or a binary alphabet, use
:func:`~torch_brain.data.pack_array`. This works without OpenCV and preserves
the dtype and layout. The time axis comes first. Scalar series, vectors and
higher-dimensional samples all use the same storage.

.. code-block:: python

    import h5py
    import numpy as np
    from torch_brain.data import LazyVideo, PackedArray, pack_array

    rng = np.random.default_rng(42)
    values = rng.choice([-1, 1], size=(100, 8)).astype(np.int8)
    with h5py.File("patterns.h5", "w") as store:
        pack_array(store, values, binary_values=(-1, 1))
        signal = PackedArray(store)
        np.testing.assert_array_equal(signal[8:24], values[8:24])

    frames = np.repeat(rng.random((30, 80, 90), dtype=np.float32), 2, axis=0)
    with h5py.File("stimulus.h5", "w") as store:
        pack_array(store, frames)
        video = LazyVideo.from_packed(np.arange(60) / 60, store, preload=True)
    np.testing.assert_array_equal(video.read_frames(4, 12), frames[4:12])

The writer accepts a NumPy array or HDF5 dataset. It reads blocks and
stores consecutive byte-identical samples once, with an eight-byte index
per input sample. A two-value palette additionally packs eight elements
per byte, padding the last byte of each sample. Values must round-trip
exactly or writing fails. Discard the destination group on a failed write.

By default the index stays in memory and the caller keeps the file open.
Open a separate HDF5 handle in each worker. With ``preload=True`` the encoded
values also stay in memory and the file can be closed. Both modes expand
only the requested samples. The index and expansion cost can outweigh the
savings for small samples or nonrepeating data. Use ordinary arrays in
that case. The HDF5 group is a separate store. Save a decoded time slice
to include it in a regular TorchBrain recording.

For a tensor loader that already knows the time indices of a complete
batch, use ``samples, index = signal.to_runs()`` with the file open. The
two returned arrays can be converted with ``torch.from_numpy``. Indexing
``samples[index[batch_indices]]`` expands just the requested batch. This
loads one decoded sample per run into memory. For binary data with few
repetitions, keeping the bit-packed representation can use less space.
