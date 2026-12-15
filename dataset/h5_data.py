"""Read immutable HDF5 snapshots of native rasters and RPC text."""

from functools import lru_cache
import json
import os
from pathlib import Path, PurePosixPath

_PREFIX = "h5://"
_SEPARATOR = "::"
_VERSION = 1
_METADATA = "_sat2world_index"
_PATHS = ("image_path", "height_path", "rpc_path")


def _h5py():
    try:
        import h5py
    except ImportError as error:
        raise RuntimeError("H5 data requires h5py. Install it with python -m pip install h5py.") from error
    return h5py


def is_h5_path(path):
    return isinstance(path, str) and path.startswith(_PREFIX)


def _source_key(relative):
    key = PurePosixPath(relative)
    if key.is_absolute() or ".." in key.parts or not key.parts:
        raise ValueError(f"Invalid dataset path in H5 index: {relative}")
    return f"data/{key.as_posix()}"


def asset_path(archive, relative):
    return f"{_PREFIX}{archive}{_SEPARATOR}{_source_key(relative)}"


@lru_cache(maxsize=4)
def _open_archive(pid, path):
    # Each spawned worker opens its own read-only file on first use.
    return _h5py().File(path, "r", rdcc_nbytes=2 * 1024**2)


def _asset(pid, path):
    archive, key = path[len(_PREFIX):].split(_SEPARATOR, 1)
    return _open_archive(pid, archive)[key]


@lru_cache(maxsize=24)
def _raster(pid, path):
    group = _asset(pid, path)
    return group["pixels"], group.get("dataset_mask"), group.attrs.get("nodata")


def read_window(path, window, include_mask):
    from dataset.io import _normalize_window

    values, dataset_mask, nodata = _raster(os.getpid(), path)
    if window is None:
        rows, cols = slice(None), slice(None)
    else:
        top, left, height, width = _normalize_window(window, *values.shape[-2:])
        rows, cols = slice(top, top + height), slice(left, left + width)
    mask = dataset_mask[rows, cols] if include_mask and dataset_mask is not None else None
    return values[:, rows, cols], nodata, mask


def read_rpc_text(path):
    return _asset(os.getpid(), path)[()].tobytes().decode("utf-8")


class H5Data:
    def __init__(self, path):
        from dataset.io import _manifest_dict_to_scenes

        self.path = Path(path).expanduser().resolve(strict=True)
        if _SEPARATOR in str(self.path):
            raise ValueError(f"H5 archive filename cannot contain {_SEPARATOR}")
        with _h5py().File(self.path, "r") as handle:
            if handle.attrs.get("sat2world_version") != _VERSION or _METADATA not in handle:
                raise ValueError(f"Unsupported or incomplete Sat2World H5 archive: {self.path}")
            meta = json.loads(handle[_METADATA][()])
        self.root = Path(meta["index"]["root"])
        self.scenes = _manifest_dict_to_scenes(self.root, meta["index"])
        self.fingerprints = {kind: {str(self.root / rel): value for rel, value in entries.items()}
                             for kind, entries in meta["fingerprints"].items()}

    def source_entries(self, kind, scenes):
        entries = self.fingerprints.get(kind)
        if entries is None:
            raise ValueError(f"H5 archive {self.path} has no {kind} source fingerprints")
        return {getattr(view, field): entries[getattr(view, field)]
                for scene in scenes for view in scene.views for field in _PATHS}

    def remap_scenes(self, scenes):
        from dataclasses import replace

        def remap(view):
            return replace(view, **{
                field: asset_path(self.path, Path(getattr(view, field)).relative_to(self.root)) for field in _PATHS
            })

        return [replace(scene, views=[remap(view) for view in scene.views]) for scene in scenes]
