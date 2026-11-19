import zipfile
from pathlib import Path

import laspy
import numpy as np
import pytest
import torch
from torch_geometric.data import Data

from clouds.datasets.fractal import (
    ATTRIBUTE_NAMES,
    ATTRIBUTE_SCALES,
    COLOR_NORMALIZATION_MAX_VALUE,
    FRACTAL,
    FRACTAL_NUM_CLASSES,
    ID_TO_Y_LUT,
    INTENSITY_CLIP_SIGMA,
    INTENSITY_LOG1P_MEAN,
    INTENSITY_LOG1P_STD,
    SPLIT_TO_RAW,
    _las_to_data,
)

RAW_CLASSES = [1, 2, 3, 4, 5, 6, 9, 17, 64, 65, 66, 0]
EXPECTED_Y = [0, 1, 2, 2, 2, 3, 4, 5, 6, -1, -1, -1]

requires_laz = pytest.mark.skipif(
    not laspy.LazBackend.detect_available(),
    reason="requires a laspy LAZ backend",
)


def make_las() -> laspy.LasData:
    header = laspy.LasHeader(point_format=8, version='1.4')
    header.scales = np.array([0.001, 0.001, 0.001])
    header.offsets = np.array([700000.0, 6200000.0, 0.0])
    las = laspy.LasData(header)

    n = len(RAW_CLASSES)
    las.x = 700000.123 + np.arange(n) * 0.25
    las.y = 6200000.567 + np.arange(n) * 0.125
    las.z = 100.0 + np.arange(n) * 0.5
    las.intensity = np.array([0, *range(100, 100 + n - 2), 65535], dtype=np.uint16)
    las.return_number = (np.arange(n) % 4 + 1).astype(np.uint8)
    las.number_of_returns = np.full(n, 5, dtype=np.uint8)
    las.scan_angle = np.linspace(-20, 20, n)
    las.red = ((200 + np.arange(n)) * 256).astype(np.uint16)
    las.green = ((100 + np.arange(n)) * 256).astype(np.uint16)
    las.blue = ((50 + np.arange(n)) * 256).astype(np.uint16)
    las.nir = ((150 + np.arange(n)) * 256).astype(np.uint16)
    las.classification = np.array(RAW_CLASSES, dtype=np.uint8)
    return las


def write_laz(path: Path, las: laspy.LasData) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    las.write(str(path))


def test_class_remapping_and_splits() -> None:
    assert FRACTAL_NUM_CLASSES == 7
    assert SPLIT_TO_RAW['trainval'] == ('train', 'val')
    assert SPLIT_TO_RAW['pred'] == ('test',)

    for raw_id, expected_y in zip(RAW_CLASSES, EXPECTED_Y, strict=True):
        assert ID_TO_Y_LUT[raw_id].item() == expected_y
    for raw_id in (0, 65, 66, 255):
        assert ID_TO_Y_LUT[raw_id].item() == -1


def test_las_to_data_preserves_precision_and_attributes() -> None:
    las = make_las()
    data = _las_to_data(las)

    xyz = np.stack(
        [
            np.asarray(las.x, dtype=np.float64),
            np.asarray(las.y, dtype=np.float64),
            np.asarray(las.z, dtype=np.float64),
        ],
        axis=1,
    )
    origin = xyz.min(axis=0)

    assert isinstance(data, Data)
    assert data.pos.dtype == torch.float32
    assert data.pos.shape == (len(RAW_CLASSES), 3)
    assert data.origin.dtype == torch.float64
    assert data.origin.shape == (1, 3)
    np.testing.assert_allclose(data.origin.numpy(), origin[None, :])
    np.testing.assert_allclose(data.pos.numpy(), (xyz - origin).astype(np.float32), atol=1e-4)
    assert data.y.tolist() == EXPECTED_Y

    occluded = np.asarray(las.return_number) > 1
    assert occluded.any() and not occluded.all()
    expected = {name: np.asarray(getattr(las, name), dtype=np.float32) / ATTRIBUTE_SCALES[name] for name in ATTRIBUTE_NAMES}
    expected['intensity'] = np.clip(
        (np.log1p(expected['intensity']) - INTENSITY_LOG1P_MEAN) / INTENSITY_LOG1P_STD,
        -INTENSITY_CLIP_SIGMA,
        INTENSITY_CLIP_SIGMA,
    )
    expected['nir'][occluded] = 0.0

    for name in ATTRIBUTE_NAMES:
        value = getattr(data, name)
        assert value.shape == (len(RAW_CLASSES), 1)
        assert value.dtype == torch.float32
        np.testing.assert_allclose(value.squeeze(-1).numpy(), expected[name])

    assert not hasattr(data, 'red')
    assert not hasattr(data, 'green')
    assert not hasattr(data, 'blue')
    assert data.color.shape == (len(RAW_CLASSES), 3)
    assert data.color.dtype == torch.float32
    expected_color = (
        np.stack([np.asarray(getattr(las, name), dtype=np.float32) for name in ('red', 'green', 'blue')], axis=-1)
        / COLOR_NORMALIZATION_MAX_VALUE
    )
    expected_color[occluded] = 0.0
    np.testing.assert_allclose(data.color.numpy(), expected_color)
    assert data.color.min() >= 0.0
    assert data.color.max() <= 1.0


def test_missing_raw_data_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match='split must be one of'):
        FRACTAL(root=str(tmp_path), split='invalid')

    with pytest.raises(FileNotFoundError, match='IGNF/FRACTAL'):
        FRACTAL(root=str(tmp_path), split='train')


@requires_laz
def test_dataset_indexes_laz_and_zip_shards(tmp_path: Path) -> None:
    root = tmp_path
    las = make_las()
    write_laz(root / 'raw' / 'train' / 'TRAIN-0744_6246-000000001.laz', las)
    (root / 'raw' / 'val').mkdir(parents=True)
    (root / 'raw' / 'test').mkdir(parents=True)

    fixture_path = root / 'fixture.laz'
    write_laz(fixture_path, las)
    with zipfile.ZipFile(root / 'raw' / 'train' / 'train-00.zip', 'w') as archive:
        archive.write(fixture_path, 'train-00/TRAIN-0744_6246-000000002.laz')

    write_laz(root / 'raw' / 'val' / 'VAL-0744_6246-000000003.laz', las)
    write_laz(root / 'raw' / 'test' / 'TEST-0744_6246-000000004.laz', las)

    train = FRACTAL(root=str(root), split='train')
    assert len(train) == 2
    assert sorted(member is None for _, member in train._samples) == [False, True]
    for idx in range(len(train)):
        data = train[idx]
        assert data.pos.shape == (len(RAW_CLASSES), 3)
        assert data.y.tolist() == EXPECTED_Y

    assert len(FRACTAL(root=str(root), split='trainval')) == 3
    assert len(FRACTAL(root=str(root), split='val')) == 1
    assert len(FRACTAL(root=str(root), split='test')) == 1
    assert len(FRACTAL(root=str(root), split='pred')) == 1


@requires_laz
def test_dataset_applies_pre_transform_then_transform(tmp_path: Path) -> None:
    write_laz(tmp_path / 'raw' / 'train' / 'TRAIN-0744_6246-000000001.laz', make_las())
    calls: list[str] = []

    def pre_transform(data: Data) -> Data:
        calls.append('pre_transform')
        data.marker = torch.tensor([1.0])
        return data

    def transform(data: Data) -> Data:
        calls.append('transform')
        assert data.marker.item() == 1.0
        return data

    dataset = FRACTAL(root=str(tmp_path), split='train', pre_transform=pre_transform, transform=transform)
    dataset[0]
    assert calls == ['pre_transform', 'transform']
