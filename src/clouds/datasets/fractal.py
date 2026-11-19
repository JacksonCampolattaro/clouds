import io
import os
import os.path as osp
import zipfile
from collections.abc import Callable, Sequence

import laspy
import numpy as np
import torch
from torch_geometric.data import Data, Dataset

from clouds.home import get_dataset_root

# FRACTAL's seven semantic classes, in the order used by the benchmark.
FRACTAL_CLASS_NAMES = {
    0: 'other',
    1: 'ground',
    2: 'vegetation',
    3: 'building',
    4: 'water',
    5: 'bridge',
    6: 'permanent structure',
}

# Raw Lidar HD classification codes left intact in the FRACTAL LAZ files.
# Low/medium/high vegetation (3/4/5) are merged into `vegetation`; artifact
# and synthetic points (65/66) are filtered out and become ignored (-1).
ID_TO_Y = {
    1: 0,
    2: 1,
    3: 2,
    4: 2,
    5: 2,
    6: 3,
    9: 4,
    17: 5,
    64: 6,
}

FRACTAL_NUM_CLASSES = len(FRACTAL_CLASS_NAMES)

# LAS `classification` is a single byte (0-255); unmapped codes are ignored.
ID_TO_Y_LUT = torch.full((256,), -1, dtype=torch.long)
for _id, _y in ID_TO_Y.items():
    ID_TO_Y_LUT[_id] = _y

IDS_TO_LABELS = dict(FRACTAL_CLASS_NAMES)

SPLIT_TO_RAW = {
    'train': ('train',),
    'trainval': ('train', 'val'),
    'val': ('val',),
    'test': ('test',),
    'pred': ('test',),
}

# FRACTAL colorizes points from 8-bit imagery and stores each channel as `value * 256`
# in the 16-bit LAS fields, so the maximum is 255 * 256 rather than 65535.
COLOR_NORMALIZATION_MAX_VALUE = 255.0 * 256.0
RETURN_NUMBER_NORMALIZATION_MAX_VALUE = 7.0

ATTRIBUTE_SCALES = {
    'intensity': 1.0,
    'return_number': RETURN_NUMBER_NORMALIZATION_MAX_VALUE,
    'number_of_returns': RETURN_NUMBER_NORMALIZATION_MAX_VALUE,
    'scan_angle': 1.0,
    'nir': COLOR_NORMALIZATION_MAX_VALUE,
}
ATTRIBUTE_NAMES = tuple(ATTRIBUTE_SCALES)

# Fixed statistics of natural log(intensity + 1), measured from 20 evenly spaced
# patches per train shard (1,600 patches, ~149M points).
INTENSITY_LOG1P_MEAN = 7.557656529819323
INTENSITY_LOG1P_STD = 1.3543330091115138
INTENSITY_CLIP_SIGMA = 3.0


def _require_laz_backend() -> None:
    if not laspy.LazBackend.detect_available():
        raise ImportError(
            "Reading FRACTAL .laz patches requires a laspy LAZ backend. "
            "Install one, for example `uv add lazrs` or `pip install lazrs`."
        )


def _find_samples(split_dirs: Sequence[str]) -> list[tuple[str, str | None]]:
    """Index extracted .laz patches and .laz members of .zip shards under the split directories."""
    samples: list[tuple[str, str | None]] = []
    for split_dir in split_dirs:
        for root, dirs, files in os.walk(split_dir):
            dirs.sort()
            for name in sorted(files):
                path = osp.join(root, name)
                lower = name.lower()
                if lower.endswith('.laz'):
                    samples.append((path, None))
                elif lower.endswith('.zip'):
                    with zipfile.ZipFile(path) as archive:
                        for member in sorted(archive.namelist()):
                            if member.lower().endswith('.laz'):
                                samples.append((path, member))
    return samples


def _read_las(path: str, member: str | None) -> laspy.LasData:
    _require_laz_backend()
    if member is None:
        return laspy.read(path)
    with zipfile.ZipFile(path) as archive, archive.open(member) as file:
        return laspy.read(io.BytesIO(file.read()))


def _las_to_data(las: laspy.LasData) -> Data:
    xyz = np.stack(
        [
            np.asarray(las.x, dtype=np.float64),
            np.asarray(las.y, dtype=np.float64),
            np.asarray(las.z, dtype=np.float64),
        ],
        axis=1,
    )
    # Lambert 93 coordinates have too many digits for float32; offset to a
    # per-patch origin while still in float64.
    origin = xyz.min(axis=0)
    pos = torch.from_numpy((xyz - origin).astype(np.float32))

    raw_labels = torch.from_numpy(np.asarray(las.classification, dtype=np.int64))
    y = ID_TO_Y_LUT[raw_labels]

    def channel(name: str) -> torch.Tensor:
        return torch.from_numpy(np.asarray(getattr(las, name), dtype=np.float32))

    values = {name: channel(name) for name in ATTRIBUTE_NAMES}
    occluded = values['return_number'] > 1
    attributes = {name: values[name].unsqueeze(-1) / ATTRIBUTE_SCALES[name] for name in ATTRIBUTE_NAMES}
    attributes['intensity'] = ((torch.log1p(attributes['intensity']) - INTENSITY_LOG1P_MEAN) / INTENSITY_LOG1P_STD).clamp(
        -INTENSITY_CLIP_SIGMA, INTENSITY_CLIP_SIGMA
    )
    attributes['nir'][occluded] = 0.0
    color = torch.stack([channel(name) for name in ('red', 'green', 'blue')], dim=-1) / COLOR_NORMALIZATION_MAX_VALUE
    color[occluded] = 0.0
    return Data(
        pos=pos,
        y=y,
        origin=torch.from_numpy(origin[None, :]),
        color=color,
        **attributes,
    )


class FRACTAL(Dataset):
    def __init__(
        self,
        root: str,
        split: str = 'train',
        transform: Callable | None = None,
        pre_transform: Callable | None = None,
        log: bool = True,
        force_reload: bool = False,
    ) -> None:
        if split not in SPLIT_TO_RAW:
            raise ValueError(f"split must be one of {sorted(SPLIT_TO_RAW)}, got {split!r}")

        self.split = split
        self.raw_splits = SPLIT_TO_RAW[split]
        super().__init__(
            root,
            transform=transform,
            pre_transform=pre_transform,
            log=log,
            force_reload=force_reload,
        )

        self._samples = _find_samples([osp.join(self.raw_dir, raw_split) for raw_split in self.raw_splits])
        if not self._samples:
            raise FileNotFoundError(
                f"No FRACTAL .laz patches found under {self.raw_dir} for split {self.split!r}. "
                f"Expected .laz files or .zip shards under {self.raw_dir}/<split>/."
            )
        _require_laz_backend()

    @property
    def raw_file_names(self) -> list[str]:
        return list(self.raw_splits)

    def download(self) -> None:
        raise FileNotFoundError(
            f"Missing FRACTAL raw data under {self.raw_dir}. Download .laz patches or .zip shards from "
            "https://huggingface.co/datasets/IGNF/FRACTAL and place them under "
            f"{self.raw_dir}/<split>/ (expected split directories: {', '.join(self.raw_splits)})."
        )

    def len(self) -> int:
        return len(self._samples)

    def get(self, idx: int) -> Data:
        path, member = self._samples[idx]
        data = _las_to_data(_read_las(path, member))
        if self.pre_transform is not None:
            data = self.pre_transform(data)
        return data


if __name__ == '__main__':
    from clouds.transforms import CenterPoints
    from clouds.visualization import show_data

    root = get_dataset_root('FRACTAL')
    dataset = FRACTAL(root=root, split='val', transform=CenterPoints([0, 1]))
    print(len(dataset))
    data = dataset[0]
    del data.origin
    show_data(data)
