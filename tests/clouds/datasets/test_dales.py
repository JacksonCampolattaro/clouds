import shutil
import tarfile
from pathlib import Path

import laspy
import numpy as np
import pytest
import torch

from clouds.datasets.dales import (
    DALES,
    ID_TO_Y_LUT,
    SPLIT_TO_RAW,
    resolve_validation_tiles,
    select_validation_tiles,
)

RAW_CLASSES = [0, 1, 2, 3, 4, 5, 6, 7, 8]
EXPECTED_Y = [-1, 0, 1, 2, 3, 4, 5, 6, 7]


def make_las(points: np.ndarray, classes: list[int] | None = None) -> laspy.LasData:
    n = len(points)
    header = laspy.LasHeader(point_format=0, version='1.2')
    header.scales = np.array([0.001, 0.001, 0.001])
    header.offsets = np.array([508000.0, 5443000.0, 0.0])
    las = laspy.LasData(header)
    las.x, las.y, las.z = points[:, 0], points[:, 1], points[:, 2]
    las.classification = np.asarray(classes if classes is not None else [1] * n, dtype=np.uint8)
    las.return_number = (np.arange(n) % 3 + 1).astype(np.uint8)
    las.number_of_returns = np.full(n, 4, dtype=np.uint8)
    las.intensity = np.zeros(n, dtype=np.uint16)
    return las


def write_las(path: Path, las: laspy.LasData) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    las.write(str(path))


def make_points(n: int, width: float = 100.0) -> np.ndarray:
    x = 508000.123 + np.linspace(0.0, width, n)
    y = 5443500.567 + np.linspace(0.0, width, n) * 0.8
    z = 100.0 + np.linspace(0.0, 20.0, n)
    return np.stack([x, y, z], axis=1)


def make_tile_file(path: Path, n: int = len(RAW_CLASSES)) -> Path:
    classes = RAW_CLASSES[:n] if n <= len(RAW_CLASSES) else None
    write_las(path, make_las(make_points(n), classes))
    return path


def make_tile(root: Path, split: str, name: str, n: int = len(RAW_CLASSES)) -> Path:
    return make_tile_file(root / 'raw' / 'dales_las' / split / f'{name}.las', n)


def make_archive(root: Path, tiles: dict[str, str]) -> Path:
    raw = root / 'raw'
    raw.mkdir(parents=True, exist_ok=True)
    archive_path = raw / DALES.RAW_ARCHIVE_NAME
    staging = root / '_staging'
    with tarfile.open(archive_path, 'w:gz') as archive:
        for split, name in tiles.items():
            path = make_tile_file(staging / split / f'{name}.las')
            archive.add(path, arcname=f'dales_las/{split}/{path.name}')
    shutil.rmtree(staging)
    return archive_path


def test_las_attributes_precision_and_metadata(tmp_path: Path) -> None:
    points = make_points(len(RAW_CLASSES), width=20.0)
    path = tmp_path / 'raw' / 'dales_las' / 'train' / 'tile0.las'
    las = make_las(points, RAW_CLASSES)
    write_las(path, las)

    dataset = DALES(root=str(tmp_path), split='trainval', chunk_size=1000.0, chunk_stride=1000.0)
    assert dataset.tile_names == ['tile0']
    data = dataset[0]

    xyz = np.stack([np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)], axis=1).astype(np.float64)
    origin = xyz.min(axis=0)

    assert data.pos.dtype == torch.float32
    assert data.pos.shape == (len(RAW_CLASSES), 3)
    np.testing.assert_allclose(data.pos.numpy(), (xyz - origin).astype(np.float32), atol=1e-4)
    assert not hasattr(data, 'intensity')
    assert not hasattr(data, 'tile_name')
    assert data.y.tolist() == EXPECTED_Y
    assert data.origin.dtype == torch.float64
    assert data.origin.shape == (1, 3)
    np.testing.assert_allclose(data.origin.numpy(), origin[None, :])
    assert data.chunk_origin.dtype == torch.float64
    assert data.chunk_origin.shape == (1, 3)
    assert data.chunk_origin.tolist() == [[0.0, 0.0, 0.0]]
    assert data.chunk_size.dtype == torch.float64
    assert data.chunk_size.tolist() == [1000.0]
    assert data.tile_id.dtype == torch.long
    assert data.tile_id.tolist() == [0]
    assert data.point_ids.tolist() == list(range(len(RAW_CLASSES)))
    assert data.return_number.dtype == torch.long
    assert data.return_number.shape == (len(RAW_CLASSES), 1)
    np.testing.assert_array_equal(
        data.return_number.squeeze(-1).numpy(),
        np.asarray(las.return_number, dtype=np.int64),
    )
    assert data.number_of_returns.dtype == torch.long
    assert data.number_of_returns.shape == (len(RAW_CLASSES), 1)
    np.testing.assert_array_equal(
        data.number_of_returns.squeeze(-1).numpy(),
        np.asarray(las.number_of_returns, dtype=np.int64),
    )
    assert len(ID_TO_Y_LUT) == 256


def test_float32_cast_before_offset_would_lose_precision(tmp_path: Path) -> None:
    points = np.array([[508000.123, 5443500.567, 100.0], [508000.123, 5443500.767, 100.0]])
    path = tmp_path / 'raw' / 'dales_las' / 'train' / 'tile0.las'
    write_las(path, make_las(points, [1, 1]))

    data = DALES(root=str(tmp_path), split='trainval', chunk_size=1000.0)[0]
    # Direct float32 casting snaps the northing to 0.5 m; the local offset keeps the 0.2 m separation.
    assert data.pos[1, 1].item() - data.pos[0, 1].item() == pytest.approx(0.2, abs=1e-3)


def test_chunking_covers_all_points_including_max_boundary(tmp_path: Path) -> None:
    points = np.array(
        [
            [508000.0, 5443000.0, 100.0],
            [508010.0, 5443010.0, 101.0],
            [508020.0, 5443020.0, 102.0],
            [508030.0, 5443030.0, 103.0],
            [508100.0, 5443100.0, 104.0],
        ]
    )
    path = tmp_path / 'raw' / 'dales_las' / 'train' / 'tile0.las'
    write_las(path, make_las(points))

    dataset = DALES(root=str(tmp_path), split='trainval', chunk_size=50.0, chunk_stride=50.0)
    point_ids = sorted(torch.cat([chunk.point_ids for chunk in dataset]).tolist())
    assert point_ids == list(range(len(points)))

    max_point_chunks = [chunk for chunk in dataset if len(chunk.point_ids) == 1]
    assert len(max_point_chunks) == 1
    assert max_point_chunks[0].point_ids.tolist() == [4]
    assert max_point_chunks[0].chunk_origin.tolist() == [[50.0, 50.0, 0.0]]


def test_overlapping_chunks_keep_original_point_ids(tmp_path: Path) -> None:
    path = tmp_path / 'raw' / 'dales_las' / 'train' / 'tile0.las'
    write_las(path, make_las(make_points(10, width=100.0)))

    dataset = DALES(root=str(tmp_path), split='trainval', chunk_size=50.0, chunk_stride=25.0)
    all_ids = torch.cat([chunk.point_ids for chunk in dataset])
    assert sorted(set(all_ids.tolist())) == list(range(10))
    assert len(all_ids) > 10
    for chunk in dataset:
        assert chunk.chunk_origin.shape == (1, 3)
        assert torch.all(chunk.point_ids >= 0) and torch.all(chunk.point_ids < 10)


def test_chunk_stride_larger_than_chunk_size_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match='must not exceed chunk_size'):
        DALES(root=str(tmp_path), chunk_size=50.0, chunk_stride=75.0)


def test_validation_tiles_are_deterministic_and_spatially_spread() -> None:
    tiles = [f'{i:04d}' for i in range(29)]
    assert SPLIT_TO_RAW['val'] == 'train'
    assert SPLIT_TO_RAW['test'] == 'test'
    assert select_validation_tiles(tiles, 0.1) == {'0000', '0014', '0028'}
    assert resolve_validation_tiles(tiles, tiles=['0003', '0004']) == {'0003', '0004'}
    with pytest.raises(ValueError, match='Unknown DALES validation tile'):
        resolve_validation_tiles(tiles, tiles=['9999'])


def test_train_val_and_test_splits_do_not_leak(tmp_path: Path) -> None:
    for i in range(5):
        make_tile(tmp_path, 'train', f'train{i}')
    for i in range(2):
        make_tile(tmp_path, 'test', f'test{i}')

    val = DALES(root=str(tmp_path), split='val', val_fraction=0.2, chunk_size=1000.0)
    train = DALES(root=str(tmp_path), split='train', val_fraction=0.2, chunk_size=1000.0)
    trainval = DALES(root=str(tmp_path), split='trainval', chunk_size=1000.0)
    test = DALES(root=str(tmp_path), split='test', chunk_size=1000.0)

    assert len(val.tile_names) == 1
    assert len(train.tile_names) == 4
    assert set(train.tile_names) | set(val.tile_names) == set(trainval.tile_names)
    assert set(train.tile_names).isdisjoint(val.tile_names)
    assert set(trainval.tile_names).isdisjoint(test.tile_names)
    assert test.tile_names == ['test0', 'test1']

    explicit_val = DALES(root=str(tmp_path), split='val', val_tiles=['train2'], chunk_size=1000.0)
    explicit_train = DALES(root=str(tmp_path), split='train', val_tiles=['train2'], chunk_size=1000.0)
    assert explicit_val.tile_names == ['train2']
    assert explicit_train.tile_names == ['train0', 'train1', 'train3', 'train4']


def test_archive_extracts_to_standard_layout_and_survives_archive_removal(tmp_path: Path) -> None:
    archive_path = make_archive(tmp_path, {'train': 'train0', 'test': 'test0'})

    dataset = DALES(root=str(tmp_path), split='trainval', chunk_size=1000.0)
    assert not (tmp_path / 'raw' / 'train').exists()
    assert (tmp_path / 'raw' / 'dales_las' / 'train' / 'train0.las').is_file()
    assert (tmp_path / 'raw' / 'dales_las' / 'test' / 'test0.las').is_file()
    assert dataset.tile_names == ['train0']

    archive_path.unlink()
    reloaded = DALES(root=str(tmp_path), split='trainval', chunk_size=1000.0)
    assert reloaded.tile_names == ['train0']
    assert len(reloaded) == len(dataset)


def test_corrupt_archive_does_not_leave_partial_layout(tmp_path: Path) -> None:
    raw = tmp_path / 'raw'
    raw.mkdir(parents=True)
    archive_path = raw / DALES.RAW_ARCHIVE_NAME
    staging = tmp_path / '_staging' / 'train' / 'train0.las'
    make_tile_file(staging)
    with tarfile.open(archive_path, 'w:gz') as archive:
        archive.add(staging, arcname='dales_las/train/train0.las')
    shutil.rmtree(tmp_path / '_staging')

    with pytest.raises(RuntimeError, match='could not find non-empty'):
        DALES(root=str(tmp_path), split='trainval', chunk_size=1000.0)
    assert not (tmp_path / 'raw' / 'dales_las').exists()


def test_missing_raw_data_raises_helpful_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match='split must be one of'):
        DALES(root=str(tmp_path), split='invalid')
    with pytest.raises(FileNotFoundError, match='Missing DALES raw data'):
        DALES(root=str(tmp_path), split='train')
