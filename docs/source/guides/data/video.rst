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
