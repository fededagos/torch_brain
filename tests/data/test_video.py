import pickle

import h5py
import numpy as np
import pytest

from torch_brain.data import Data, Interval, IrregularTimeSeries, LazyVideo, pack_video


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


@pytest.mark.parametrize("preload", [True, False])
@pytest.mark.parametrize("binary", [True, False])
def test_packed(tmp_path, preload, binary):
    times = np.array([0.0, 0.3, 1.0, 1.0, 1.4, 1.8, 2.1])
    movie = np.arange(21, dtype=np.float16).reshape(7, 3, 1)
    if binary:
        movie = (movie % 2 * 2 - 1).astype(np.int8)
    movie[2:5] = movie[1]
    with h5py.File(tmp_path / "store.h5", "w") as f:
        pack_video(f, movie, block_size=2, binary_values=(-1, 1) if binary else None)
        assert len(f["pixels"]) == (3 if binary else 4)
        video = LazyVideo.from_packed(times, f, preload=preload)
        if preload:
            f.close()
        result = Data(camera=video, domain="auto").slice(0.3, 1.4).camera
        assert type(result) is IrregularTimeSeries
        np.testing.assert_allclose(result.timestamps, [0, 0.7, 0.7])
        np.testing.assert_array_equal(result.frames, movie[1:4])
        np.testing.assert_array_equal(
            video.slice(1.0, 1.4, False).timestamps, [1.0, 1.0]
        )
        assert video.slice(4, 5).frames.shape == (0, 3, 1)
        assert result.frames.dtype == movie.dtype
        mask = np.arange(7) % 3 == 0
        np.testing.assert_array_equal(video.select_by_mask(mask).frames, movie[mask])
        np.testing.assert_array_equal(
            video.select_by_interval(Interval(0.0, 1.0)).frames, movie[:2]
        )
        with pytest.raises(IndexError):
            video.read_frames(-1, 4)
        with pytest.raises(NotImplementedError):
            video.to_hdf5(f)
        with video:
            video.materialize()
        np.testing.assert_array_equal(video.frames, movie)


def test_bits_and_validation(tmp_path):
    movie = np.array([0.0, -0.0, np.nan, np.nan], dtype="f4").reshape(-1, 1, 1)
    with h5py.File(tmp_path / "store.h5", "w") as f:
        with pytest.raises(ValueError, match="represented"):
            pack_video(f.create_group("bad"), movie, binary_values=(0, 1))
        group = f.create_group("good")
        pack_video(group, movie, block_size=1)
        for t in [[1, 2, 4, 0], [1, 2, np.nan, 4], []]:
            with pytest.raises(ValueError):
                LazyVideo.from_packed(t, group)
        video = LazyVideo.from_packed(np.arange(4), group)
        assert video.read_frames(0, 4).tobytes() == movie.tobytes()
        group["index"][1] = 9
        with pytest.raises(ValueError, match="index"):
            LazyVideo.from_packed(np.arange(4), group)


def test_contiguous_views(tmp_path):
    frames = np.arange(12).reshape(6, 1, 2)
    frames[4] = frames[3]
    with h5py.File(tmp_path / "frames.h5", "w") as file:
        pack_video(file, frames)
        video = LazyVideo.from_packed(np.arange(6), file, preload=True)
    view = video.read_frames(0, 4, copy=False)
    assert np.shares_memory(view, video.read_frames(3, 4, copy=False))
    assert not np.shares_memory(view, video.read_frames(0, 4))
    np.testing.assert_array_equal(video.read_frames(3, 6, copy=False), frames[3:])
    np.testing.assert_array_equal(video.slice(0, video.domain.end[0]).frames, frames)


def test_numpy_only(monkeypatch, tmp_path):
    import sys

    monkeypatch.setitem(sys.modules, "cv2", None)
    with pytest.raises(ImportError, match=r"torch_brain\[video\]"):
        LazyVideo([0.0], "unused.avi")
    frames = np.arange(60, dtype=np.float32).reshape(5, 2, 2, 3)
    with h5py.File(tmp_path / "data.h5", "w") as store:
        pack_video(store, frames)
        recording = Data(
            video=LazyVideo.from_packed(np.arange(5), store), domain="auto"
        )
        clip = recording.slice(1, 4)
        clip.save(tmp_path / "clip.h5")
    with Data.load(tmp_path / "clip.h5") as saved:
        np.testing.assert_array_equal(saved.video.frames, frames[1:4])
        np.testing.assert_array_equal(saved.video.frame_indices, [1, 2, 3])


def test_seek_policy(camera, monkeypatch):
    path, rgb = camera
    with LazyVideo(
        np.arange(len(rgb)), path, cache_frames=2, channel_format="NHWC"
    ) as video:
        real = video._source.capture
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
