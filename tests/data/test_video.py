import pickle

import h5py
import numpy as np
import pytest

from torch_brain.data import Data, Interval, IrregularTimeSeries, LazyVideo
from torch_brain.data.video import _Capture


@pytest.fixture
def camera(tmp_path):
    cv2 = pytest.importorskip("cv2")
    path = tmp_path / "test.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"FFV1"), 30, (18, 12))
    assert writer.isOpened()
    rgb = np.random.default_rng(42).integers(256, size=(11, 12, 18, 3), dtype=np.uint8)
    for frame in rgb:
        writer.write(frame[:, :, ::-1])
    writer.release()
    return path, rgb


@pytest.mark.parametrize("layout", ["NCHW", "NHWC"])
@pytest.mark.parametrize("color", ["RGB", "G"])
def test_camera(camera, layout, color):
    import cv2

    path, rgb = camera
    times = np.arange(len(rgb), dtype=float)
    expected = np.stack([cv2.resize(frame, (8, 6)) for frame in rgb])
    if color == "G":
        expected = np.stack(
            [cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in expected]
        )[..., None]
    if layout == "NCHW":
        expected = expected.transpose(0, 3, 1, 2)
    with LazyVideo(
        times,
        path,
        resize=(6, 8),
        colorspace=color,
        channel_format=layout,
        cache_frames=2,
    ) as video:
        first = video.slice(0, 5)
        np.testing.assert_array_equal(first.frames, expected[:5])
        first.frames[:] = 0
        for a, b in [(3, 7), (7, 10), (0, 3), (10, 11), (2, 2)]:
            window = video.slice(a, b)
            np.testing.assert_array_equal(window.frames, expected[a:b])
            np.testing.assert_array_equal(window.frame_indices, np.arange(a, b))
            np.testing.assert_array_equal(window.timestamps, np.arange(b - a))
        worker = pickle.loads(pickle.dumps(video))
        np.testing.assert_array_equal(worker.read_frames(3, 6), expected[3:6])
        worker.close()
    assert isinstance(video._source, _Capture)
    assert video._source.capture is None


def test_camera_failures(camera, monkeypatch):
    path, rgb = camera
    times = np.arange(len(rgb))
    with pytest.raises(OSError):
        LazyVideo(times, path.with_suffix(".missing"))
    with pytest.raises(RuntimeError):
        LazyVideo(times[1:], path)
    with pytest.raises(ValueError):
        LazyVideo(times, path, colorspace="BGR")
    with pytest.raises(ValueError):
        LazyVideo(times, path, channel_format="HW")
    with pytest.raises(ValueError):
        LazyVideo(times, path, resize=(10, 0))
    with pytest.raises(ValueError):
        LazyVideo(times, path, cache_frames=-1)
    with LazyVideo(times, path) as video:

        class Broken:
            def read(self):
                return False, None

            def release(self):
                pass

        monkeypatch.setattr(video._source, "capture", Broken())
        with pytest.raises(OSError, match="decode"):
            video.read_frames(0, 1)
        np.testing.assert_array_equal(
            video.read_frames(1, 2), rgb[1:2].transpose(0, 3, 1, 2)
        )


def test_missing_dependency(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "cv2", None)
    with pytest.raises(ImportError, match=r"torch_brain\[video\]"):
        LazyVideo([0.0], "unused.avi")


def test_time_selection(camera, tmp_path):
    path, rgb = camera
    times = np.array([0.0, 0.3, 1.0, 1.0, 1.4, 1.8, 2.1, 2.4, 3.8, 4.0, 5.0])
    for invalid in [times[::-1], times + np.nan, []]:
        with pytest.raises(ValueError):
            LazyVideo(invalid, path)
    with LazyVideo(times, path, channel_format="NHWC") as video:
        clip = Data(camera=video, domain="auto").slice(0.3, 1.4)
        assert type(clip.camera) is IrregularTimeSeries
        np.testing.assert_allclose(clip.camera.timestamps, [0, 0.7, 0.7])
        np.testing.assert_array_equal(clip.camera.frames, rgb[1:4])
        np.testing.assert_array_equal(
            video.slice(1.0, 1.4, False).timestamps, [1.0, 1.0]
        )
        assert video.slice(7, 8).frames.shape == (0, *rgb.shape[1:])
        mask = np.arange(len(times)) % 3 == 0
        np.testing.assert_array_equal(video.select_by_mask(mask).frames, rgb[mask])
        np.testing.assert_array_equal(
            video.select_by_interval(Interval(0.0, 1.0)).frames, rgb[:2]
        )
        with pytest.raises(IndexError):
            video.read_frames(-1, 4)
        clip.save(tmp_path / "clip.h5")
        with Data.load(tmp_path / "clip.h5") as saved:
            np.testing.assert_array_equal(saved.camera.frames, rgb[1:4])
        with (
            h5py.File(tmp_path / "lazy.h5", "w") as file,
            pytest.raises(NotImplementedError),
        ):
            video.to_hdf5(file)
        video.materialize()
        np.testing.assert_array_equal(video.frames, rgb)


def test_seek_policy(camera, monkeypatch):
    path, rgb = camera
    with LazyVideo(
        np.arange(len(rgb)), path, cache_frames=2, channel_format="NHWC"
    ) as video:
        assert isinstance(video._source, _Capture)
        real = video._source.capture
        assert real is not None
        calls = []

        class Spy:
            def set(self, key, index):
                calls.append(index)
                return real.set(key, index)

            def release(self):
                real.release()

            def read(self):
                return real.read()

        monkeypatch.setattr(video._source, "capture", Spy())
        for a, b in [(0, 3), (3, 6), (4, 9)]:
            np.testing.assert_array_equal(video.read_frames(a, b), rgb[a:b])
        assert calls == []
        np.testing.assert_array_equal(video.read_frames(1, 4), rgb[1:4])
        assert calls == [1]
