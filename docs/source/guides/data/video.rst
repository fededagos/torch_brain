Timestamped video
=================

Use :class:`~torch_brain.data.LazyVideo` when you need camera or stimulus frames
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

Numeric stimuli
---------------

For normalized floating-point movies or signed white noise, use
:func:`~torch_brain.data.pack_video` with NumPy arrays or HDF5 datasets.
It compares the bytes of neighboring frames, stores one copy of each run
and builds a frame index. Binary stimuli can also use one bit per pixel.
The reader restores the original dtype, shape and values without OpenCV.

.. code-block:: python

    import h5py
    import numpy as np
    from torch_brain.data import LazyVideo, pack_video

    stimulus = np.load("noise.npy", mmap_mode="r")
    times = np.arange(len(stimulus)) / 60
    with h5py.File("noise-index.h5", "w") as store:
        pack_video(store, stimulus, binary_values=(-1, 1))

    with h5py.File("noise-index.h5", "r") as store:
        video = LazyVideo.from_packed(times, store, preload=True)
    frames = video.read_frames(30, 60)
    np.testing.assert_array_equal(frames, stimulus[30:60])

Omit ``binary_values`` for general numeric data. The writer rejects a
palette that cannot reproduce every pixel exactly. Use a fresh group and
publish the file only after writing succeeds. Keep the timestamps with the
recording, in the same order used for packing.

By default, the frame index is in memory and the packed pixels stay on disk.
Keep the HDF5 file open in the reading process. With ``preload=True``, the
compact pixels are also resident, and the file can be closed. Windows expand
on demand. A preloaded window with no repetitions or binary coding can use
``read_frames(start, end, copy=False)`` to share storage. Treat the result
as read-only. Where most consecutive frames are distinct, consider keeping
a conventional :class:`~torch_brain.data.RegularTimeSeries` in RAM.

The lazy reader is a runtime object. To save a decoded clip using
``Data.save``, slice the recording first. Calling ``materialize()`` on the
entire reader decodes all frames in memory and turns it into an ordinary
irregular time series. This can require much more RAM than the packed store.
