import hashlib
import os
import os.path as osp
import shutil
import tarfile
import tempfile
from collections.abc import Callable, Sequence

import laspy
import numpy as np
import torch
from torch_geometric.data import Data, InMemoryDataset

from clouds.home import get_dataset_root

# Class names keyed by the raw 1-indexed LAS `classification` ids. Id 0 marks
# "unknown" points, kept for scene continuity but excluded from evaluation.
DALES_CLASS_NAMES = {
    0: 'unknown',
    1: 'ground',
    2: 'vegetation',
    3: 'cars',
    4: 'trucks',
    5: 'power lines',
    6: 'fences',
    7: 'poles',
    8: 'buildings',
}

# Remap the raw ids to the contiguous 0-based ids models are trained against,
# matching the other semantic-segmentation loaders in `clouds`.
ID_TO_Y = {raw: raw - 1 for raw in range(1, len(DALES_CLASS_NAMES))}

DALES_NUM_CLASSES = len(ID_TO_Y)  # excludes the ignored "unknown" points

# LAS `classification` is a single byte (0-255); anything outside `ID_TO_Y`
# maps to the ignored (-1) class rather than raising.
ID_TO_Y_LUT = torch.full((256,), -1, dtype=torch.long)
ID_TO_Y_LUT[1 : len(DALES_CLASS_NAMES)] = torch.arange(DALES_NUM_CLASSES, dtype=torch.long)

IDS_TO_LABELS = {raw - 1: name for raw, name in DALES_CLASS_NAMES.items() if raw}

# DALES ships `train/` and `test/` tiles and has no official validation split.
# Reserve a deterministic, spatially spread subset of the training tiles for
# `val` and keep `test` held out for final evaluation.
SPLIT_TO_RAW = {
    'train': 'train',
    'trainval': 'train',
    'val': 'train',
    'test': 'test',
    'pred': 'test',
}


def select_validation_tiles(tile_names: Sequence[str], fraction: float) -> set[str]:
    """Choose a deterministic, spatially spread validation subset of the tiles."""
    count = min(len(tile_names), max(1, round(len(tile_names) * fraction)))
    indices = np.linspace(0, len(tile_names) - 1, count).round().astype(int)
    return {tile_names[i] for i in indices}


def resolve_validation_tiles(
    tile_names: Sequence[str],
    fraction: float = 0.1,
    tiles: Sequence[str] | None = None,
) -> set[str]:
    """Resolve the held-out validation tiles, honoring an explicit list.

    ``tiles`` holds tile stems, i.e. LAS filenames without the extension.
    """
    resolved = select_validation_tiles(tile_names, fraction) if tiles is None else set(tiles)
    if unknown := resolved - set(tile_names):
        raise ValueError(f"Unknown DALES validation tile(s): {sorted(unknown)}")
    return resolved


def _grid_starts(low: float, high: float, step: float) -> np.ndarray:
    starts = np.arange(low, high, step)
    return starts if starts.size else np.array([low])


def _cell_mask(coords: np.ndarray, start: float, size: float, coord_max: float) -> np.ndarray:
    end = start + size
    return (coords >= start) & ((coords <= end) if end >= coord_max else (coords < end))


def _las_file_names(path: str) -> list[str]:
    return sorted(name for name in os.listdir(path) if name.lower().endswith('.las'))


def _has_las_files(path: str) -> bool:
    return osp.isdir(path) and bool(_las_file_names(path))


def _has_complete_layout(path: str) -> bool:
    return all(_has_las_files(osp.join(path, split)) for split in ('train', 'test'))


class DALES(InMemoryDataset):
    RAW_ARCHIVE_NAME = 'dales_semantic_segmentation_las.tar.gz'
    RAW_LAYOUT_DIR = 'dales_las'

    def __init__(
        self,
        root: str,
        split: str = 'train',
        chunk_size: float = 50.0,
        chunk_stride: float | None = None,
        min_points: int = 0,
        val_fraction: float = 0.1,
        val_tiles: Sequence[str] | None = None,
        transform: Callable | None = None,
        pre_transform: Callable | None = None,
        pre_filter: Callable | None = None,
        force_reload: bool = False,
    ) -> None:
        if split not in SPLIT_TO_RAW:
            raise ValueError(f"split must be one of {sorted(SPLIT_TO_RAW)}, got {split!r}")

        self.split = split
        self.raw_split = SPLIT_TO_RAW[split]
        self.chunk_size = float(chunk_size)
        self.chunk_stride = float(chunk_size if chunk_stride is None else chunk_stride)
        self.min_points = int(min_points)
        self.val_fraction = float(val_fraction)
        self.val_tiles = tuple(val_tiles) if val_tiles is not None else None

        if self.chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")
        if self.chunk_stride <= 0:
            raise ValueError(f"chunk_stride must be positive, got {chunk_stride}")
        if self.chunk_stride > self.chunk_size:
            raise ValueError(
                f"chunk_stride ({self.chunk_stride:g}) must not exceed chunk_size ({self.chunk_size:g}); "
                "a larger stride leaves gaps between chunks."
            )
        if self.min_points < 0:
            raise ValueError(f"min_points must be non-negative, got {min_points}")
        if not 0 < self.val_fraction <= 1:
            raise ValueError(f"val_fraction must be in (0, 1], got {val_fraction}")

        super().__init__(
            root,
            transform=transform,
            pre_transform=pre_transform,
            pre_filter=pre_filter,
            force_reload=force_reload,
        )
        self.load(self.processed_paths[0])
        self.tile_names = [osp.splitext(name)[0] for name in self._selected_las_files()]

    @property
    def raw_file_names(self) -> list[str]:
        # The official archive extracts to `dales_las/{train,test}`. Keying on
        # the split directory lets already-extracted trees work without the
        # original tarball and triggers extraction when the archive is present.
        return [osp.join(self.RAW_LAYOUT_DIR, self.raw_split)]

    @property
    def _processed_tag(self) -> str:
        # `train` excludes the validation tiles while `trainval` keeps them all,
        # so they need separate caches keyed on the validation selection.
        if self.split not in ('train', 'val'):
            return self.raw_split
        if self.val_tiles is None:
            return f"{self.split}_frac{self.val_fraction:g}"
        digest = hashlib.sha256("\n".join(sorted(self.val_tiles)).encode()).hexdigest()[:8]
        return f"{self.split}_tiles-{digest}"

    @property
    def processed_file_names(self) -> list[str]:
        # Encode every chunking parameter that changes the resulting data in the
        # filename, so that changing them triggers reprocessing instead of
        # silently loading stale chunks.
        tag = f"chunks_size{self.chunk_size:g}_stride{self.chunk_stride:g}_minpts{self.min_points}_{self._processed_tag}.pt"
        return [tag]

    def download(self) -> None:
        archive_path = osp.join(self.raw_dir, self.RAW_ARCHIVE_NAME)
        if not osp.isfile(archive_path):
            raise FileNotFoundError(
                f"Missing DALES raw data under {self.raw_dir}: expected extracted "
                f"'{self.RAW_LAYOUT_DIR}/{{train,test}}' directories or the archive "
                f"'{archive_path}'. Request the archive from the authors and place it there."
            )
        self._extract_archive(archive_path)

    def _extract_archive(self, archive_path: str) -> None:
        target = osp.join(self.raw_dir, self.RAW_LAYOUT_DIR)
        if _has_complete_layout(target):
            return

        os.makedirs(self.raw_dir, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.raw_dir, prefix='.extract-') as extract_dir:
            with tarfile.open(archive_path, 'r:gz') as tar:
                tar.extractall(path=extract_dir, filter='data')

            nested = osp.join(extract_dir, self.RAW_LAYOUT_DIR)
            if not _has_complete_layout(nested):
                raise RuntimeError(
                    f"Extracted '{archive_path}' but could not find non-empty "
                    f"'{self.RAW_LAYOUT_DIR}/train' and '{self.RAW_LAYOUT_DIR}/test' "
                    "directories with .las tiles. Please check the archive contents."
                )

            if osp.isdir(target):
                shutil.rmtree(target)
            shutil.move(nested, target)

    def _selected_las_files(self) -> list[str]:
        split_dir = osp.join(self.raw_dir, self.RAW_LAYOUT_DIR, self.raw_split)
        if not osp.isdir(split_dir):
            raise FileNotFoundError(
                f"Expected raw split directory {split_dir} to exist; found nothing. Re-check the raw archive contents."
            )

        las_files = _las_file_names(split_dir)
        if not las_files:
            raise FileNotFoundError(f"No .las files found in {split_dir}.")

        if self.split in ('train', 'val'):
            tile_names = [osp.splitext(name)[0] for name in las_files]
            val_tiles = resolve_validation_tiles(tile_names, self.val_fraction, self.val_tiles)
            keep = val_tiles if self.split == 'val' else set(tile_names) - val_tiles
            las_files = [name for name, tile in zip(las_files, tile_names, strict=True) if tile in keep]
            if not las_files:
                raise ValueError(f"No .las files left for split {self.split!r}.")

        return las_files

    def process(self) -> None:
        split_dir = osp.join(self.raw_dir, self.RAW_LAYOUT_DIR, self.raw_split)
        data_list: list[Data] = []
        for tile_id, las_name in enumerate(self._selected_las_files()):
            data_list.extend(self._chunk_tile(osp.join(split_dir, las_name), tile_id))

        if self.pre_filter is not None:
            data_list = [d for d in data_list if self.pre_filter(d)]

        if self.pre_transform is not None:
            data_list = [self.pre_transform(d) for d in data_list]

        self.save(data_list, self.processed_paths[0])

    def _chunk_tile(self, las_path: str, tile_id: int) -> list[Data]:
        """Read one .las tile and split it into square (x, y) chunks.

        This follows the standard KPConv large-scene chunking approach: lay a
        regular grid over the tile's (x, y) bounding box with cell size
        `chunk_size` and step `chunk_stride` between cell origins, then assign
        every point to every grid cell whose square footprint contains it. With
        `chunk_stride < chunk_size` this produces overlapping chunks (each point
        can fall into more than one chunk and keeps the same ``point_ids``);
        with `chunk_stride == chunk_size` (the default) it produces a
        non-overlapping partition covering every tile point exactly once.

        Positions are tile-local: the tile's minimum corner is subtracted in
        float64 before converting to float32, preserving centimetre precision
        for UTM coordinates. Each chunk records the tile's global ``origin``,
        its tile-local ``chunk_origin``, ``chunk_size``, ``tile_id``, and
        ``point_ids`` (indices into the original tile) so predictions can be
        stitched back to full-resolution tiles.
        """
        las = laspy.read(las_path)
        xyz = np.asarray(las.xyz, dtype=np.float64)
        origin = xyz.min(axis=0)
        local = xyz - origin

        # DALES stores per-point semantic class in the standard LAS
        # `classification` field (0 = "unknown", 1-8 = the labeled classes).
        # Remap to contiguous 0-based ids, with -1 for the ignored "unknown"
        # points.
        labels = ID_TO_Y_LUT.numpy()[np.asarray(las.classification, dtype=np.int64)]

        return_number = np.asarray(las.return_number, dtype=np.int64)[:, None]
        number_of_returns = np.asarray(las.number_of_returns, dtype=np.int64)[:, None]

        x, y = local[:, 0], local[:, 1]
        x_max, y_max = x.max(), y.max()
        x_starts = _grid_starts(0.0, x_max, self.chunk_stride)
        y_starts = _grid_starts(0.0, y_max, self.chunk_stride)
        x_masks = [_cell_mask(x, x0, self.chunk_size, x_max) for x0 in x_starts]
        y_masks = [_cell_mask(y, y0, self.chunk_size, y_max) for y0 in y_starts]
        min_points = max(1, self.min_points)

        chunks: list[Data] = []
        for x0, in_x in zip(x_starts, x_masks, strict=True):
            if not np.any(in_x):
                continue
            for y0, in_y in zip(y_starts, y_masks, strict=True):
                indices = np.flatnonzero(in_x & in_y)
                if indices.size < min_points:
                    continue

                chunks.append(
                    Data(
                        pos=torch.from_numpy(local[indices].astype(np.float32)),
                        y=torch.from_numpy(labels[indices]),
                        return_number=torch.from_numpy(return_number[indices]),
                        number_of_returns=torch.from_numpy(number_of_returns[indices]),
                        origin=torch.from_numpy(origin[None, :]),
                        chunk_origin=torch.tensor([[x0, y0, 0.0]], dtype=torch.float64),
                        chunk_size=torch.tensor([self.chunk_size], dtype=torch.float64),
                        tile_id=torch.tensor([tile_id], dtype=torch.long),
                        point_ids=torch.from_numpy(indices.astype(np.int64, copy=False)),
                    )
                )

        return chunks


if __name__ == '__main__':
    from clouds.transforms import CenterPoints
    from clouds.visualization import show_data

    root = get_dataset_root('DALES')
    dataset = DALES(root=root, transform=CenterPoints([0, 1]))
    print(len(dataset))
    show_data(dataset[0])
