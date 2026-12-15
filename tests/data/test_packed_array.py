import h5py
import numpy as np
import pytest

from torch_brain.data import (
    Data,
    Interval,
    IrregularTimeSeries,
    LazyVideo,
    PackedArray,
    pack_array,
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
        pack_array(f, movie, block_size=2, binary_values=(-1, 1) if binary else None)
        assert len(f["values"]) == (3 if binary else 4)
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
            pack_array(f.create_group("bad"), movie, binary_values=(0, 1))
        group = f.create_group("good")
        pack_array(group, movie, block_size=1)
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
        pack_array(file, frames)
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
        pack_array(store, frames)
        recording = Data(
            video=LazyVideo.from_packed(np.arange(5), store), domain="auto"
        )
        clip = recording.slice(1, 4)
        clip.save(tmp_path / "clip.h5")
    with Data.load(tmp_path / "clip.h5") as saved:
        np.testing.assert_array_equal(saved.video.frames, frames[1:4])
        np.testing.assert_array_equal(saved.video.frame_indices, [1, 2, 3])


@pytest.mark.parametrize("preload", [True, False])
@pytest.mark.parametrize("binary", [True, False])
@pytest.mark.parametrize("shape", [(), (5,), (3, 5), (1, 2, 2, 3)])
def test_time_axis(tmp_path, preload, binary, shape):
    rng = np.random.default_rng(42)
    values = rng.choice([-1, 1], size=(15, *shape)).astype(">i2")
    values[2:9] = values[1]
    with h5py.File(tmp_path / "array.h5", "w") as f:
        source = f.create_dataset("source", data=values)
        store = f.create_group("packed")
        pack_array(
            store, source, binary_values=(-1, 1) if binary else None, block_size=3
        )
        data = PackedArray(store, preload=preload)
        if preload:
            f.close()
        assert data.shape == values.shape
        assert data.dtype == values.dtype
        assert data.ndim == values.ndim
        samples, index = data.to_runs()
        assert len(samples) < len(data)
        assert samples[index].tobytes() == values.tobytes()
        samples[...] = 0
        index[...] = 0
        assert data[:].tobytes() == values.tobytes()
        for index in [
            1,
            -1,
            slice(None),
            slice(8, 1, -2),
            slice(2, 2),
            [4, 2, 12, 4],
            np.arange(15) % 2 == 0,
        ]:
            assert data[index].tobytes() == values[index].tobytes()
        with pytest.raises(IndexError):
            data[len(data)]


def test_private_copy(tmp_path):
    with h5py.File(tmp_path / "array.h5", "w") as f:
        pack_array(f, np.arange(30))
        data = PackedArray(f, preload=True)
    data[:][0] = 100
    assert data[0] == 0
    assert not data.read(slice(5), copy=False).flags.writeable


def test_invalid_input(tmp_path):
    with h5py.File(tmp_path / "store.h5", "w") as f:
        for bad in [np.array(1), np.empty((1, 0)), np.array(["hi"])]:
            with pytest.raises(ValueError):
                pack_array(f, bad)
        with pytest.raises(ValueError, match="distinct"):
            pack_array(f.create_group("bad"), np.ones(2), binary_values=(1, 1))
        good = f.create_group("good")
        pack_array(good, np.array([3, 3, 3]))
        with pytest.raises(ValueError, match="spatial"):
            LazyVideo.from_packed(np.arange(3), good)
        with pytest.raises(ValueError, match="empty"):
            pack_array(good, np.arange(2))
        good.attrs["sample_shape"] = [5]
        with pytest.raises(ValueError, match="shape"):
            PackedArray(good)
