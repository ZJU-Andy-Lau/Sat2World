"""Package a Sat2World dataset root as one H5 archive of native, window-readable pixels."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import fcntl
from hashlib import sha256
import json
from pathlib import Path
from shutil import get_terminal_size
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

from dataset.h5_data import _h5py, _METADATA, _PATHS, _source_key, _VERSION
from dataset.io import _scenes_to_manifest_dict, read_cached_scene_index, scan_dataset_root
from dataset.phase1_dataset import discover_root


_MAX_PREFETCH_BYTES = 128 * 1024**2

class PackProgress:
    def __init__(self, total):
        self.total = total
        self.started = monotonic()
        self.terminal = sys.stderr.isatty()
        self.interval = .5 if self.terminal else 15.
        self.next_report = self.started

    def show(self, completed, current, *, finished=False):
        now = monotonic()
        if now < self.next_report and not finished:
            return
        self.next_report = now + self.interval
        fraction = completed / self.total
        elapsed = now - self.started
        remaining = elapsed * (self.total - completed) / completed if completed else None
        elapsed_text = str(timedelta(seconds=int(elapsed)))
        eta_text = str(timedelta(seconds=int(remaining))) if remaining is not None else "--:--:--"
        filled = int(16 * fraction)
        bar = "#" * filled + "-" * (16 - filled)
        line = (f"[pack] [{bar}] {fraction:6.1%} {completed}/{self.total} files "
                f"elapsed {elapsed_text} ETA {eta_text}")
        if self.terminal:
            width = get_terminal_size(fallback=(120, 24)).columns - 1
            room = width - len(line) - 2
            if room >= 4:
                display = current if len(current) <= room else f"...{current[-(room - 3):]}"
                line = f"{line}  {display}"
            line = line[:width]
            print(f"\r{line}\033[K", end="\n" if finished else "", file=sys.stderr, flush=True)
        else:
            print(f"{line}  {current}", file=sys.stderr, flush=True)


def _stat(path):
    state = path.stat()
    return [state.st_size, state.st_mtime_ns]


def _sha256(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def _create_raster_datasets(group, shape, dtype, nodata, tile, compression, with_mask):
    channels, height, width = shape
    chunk = (min(tile, height), min(tile, width))
    pixels = group.create_dataset("pixels", shape, dtype=dtype, chunks=(channels, *chunk), compression=compression)
    if nodata is not None:
        group.attrs["nodata"] = nodata
    mask = (group.create_dataset("dataset_mask", (height, width), dtype=np.bool_, chunks=chunk, compression=compression)
            if with_mask else None)
    return pixels, mask


def _check_raster_shape(raster, path, full_hw, with_mask):
    actual = (int(raster.height), int(raster.width))
    if with_mask and actual != full_hw:
        raise ValueError(f"Raster shape disagrees with scene index for {path}: {actual} vs {full_hw}")
    return int(raster.count), *actual


def _pack_raster(group, path, full_hw, tile, compression, *, with_mask):
    import rasterio
    from rasterio.windows import Window

    with rasterio.open(path) as raster:
        shape = _check_raster_shape(raster, path, full_hw, with_mask)
        _, height, width = shape
        pixels, mask = _create_raster_datasets(group, shape, raster.dtypes[0], raster.nodata,
                                              tile, compression, with_mask)
        for top in range(0, height, tile):
            bottom = min(top + tile, height)
            window = Window(0, top, width, bottom - top)
            pixels[:, top:bottom] = raster.read(window=window)
            if mask is not None:
                mask[top:bottom] = raster.dataset_mask(window=window) > 0


def _pack_file(handle, path, relative, full_hw, field, tile, compression, include_sha256):
    stamp = _stat(path)
    key = _source_key(relative)
    if field == "rpc_path":
        handle[key] = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    else:
        _pack_raster(handle.create_group(key), path, full_hw, tile, compression, with_mask=field == "image_path")
    digest = _sha256(path) if include_sha256 else None
    if _stat(path) != stamp:
        raise ValueError(f"Source changed during packing: {path}")
    return stamp, digest


def _prefetch_file(path, full_hw, field, include_sha256):
    # Each worker opens its own raster and never touches the HDF5 writer.
    stamp = _stat(path)
    mask, nodata = None, None
    if field == "rpc_path":
        values = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    else:
        import rasterio

        with rasterio.open(path) as raster:
            with_mask = field == "image_path"
            channels, height, width = _check_raster_shape(raster, path, full_hw, with_mask)
            bytes_per_pixel = channels * np.dtype(raster.dtypes[0]).itemsize + 2 * with_mask
            if height * width * bytes_per_pixel > _MAX_PREFETCH_BYTES:
                # Oversized rasters use the existing stripe writer to bound memory.
                return None
            values = raster.read()
            nodata = raster.nodata
            if with_mask:
                mask = raster.dataset_mask() > 0
    digest = _sha256(path) if include_sha256 else None
    if _stat(path) != stamp:
        raise ValueError(f"Source changed during packing: {path}")
    return values, mask, nodata, stamp, digest


def _write_prefetched(handle, relative, field, tile, compression, result):
    values, mask, nodata, stamp, digest = result
    key = _source_key(relative)
    if field == "rpc_path":
        handle[key] = values
    else:
        pixels, mask_dataset = _create_raster_datasets(handle.create_group(key), values.shape, values.dtype,
                                                       nodata, tile, compression, mask is not None)
        pixels[...] = values
        if mask_dataset is not None:
            mask_dataset[...] = mask
    return stamp, digest


def _archive_sources(handle, root, files, progress, tile, compression, include_sha256, workers):
    stat, hashes = {}, {}
    read_wait = write_time = 0.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        remaining = iter(files)
        queue = deque()

        def submit():
            item = next(remaining, None)
            if item is not None:
                relative, full_hw, field = item
                queue.append(pool.submit(_prefetch_file, root / relative, full_hw, field, include_sha256))

        if workers > 1:
            for _ in range(workers):
                submit()
        try:
            for relative, full_hw, field in files:
                progress.show(len(stat), relative)
                result = None
                if workers > 1:
                    future = queue.popleft()
                    started = monotonic()
                    result = future.result()
                    read_wait += monotonic() - started
                    submit()
                started = monotonic()
                if result is None:
                    stamp, digest = _pack_file(handle, root / relative, relative, full_hw, field,
                                               tile, compression, include_sha256)
                else:
                    stamp, digest = _write_prefetched(handle, relative, field, tile, compression, result)
                write_time += monotonic() - started
                stat[relative] = stamp
                if include_sha256:
                    hashes[relative] = digest
        finally:
            for future in queue:
                future.cancel()
    if workers > 1:
        print(f"\n[pack] Waited {read_wait:.1f}s for prefetched reads. H5 writes and streamed inputs took "
              f"{write_time:.1f}s before final close.", file=sys.stderr, flush=True)
    fingerprints = {"stat": stat}
    if include_sha256:
        fingerprints["sha256"] = hashes
    return fingerprints


def pack(root, output, *, scene_ids=None, tile=256, compression="lzf", index_cache=None, include_sha256=False,
         workers=1):
    if workers < 1:
        raise ValueError("workers must be positive")
    root = discover_root(root).resolve()
    output = Path(output).expanduser().absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    h5py = _h5py()
    with output.with_suffix(output.suffix + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Archive already exists: {output}")
        scenes = read_cached_scene_index(root, index_cache) if index_cache else scan_dataset_root(root)
        if scene_ids is not None:
            missing = set(scene_ids) - {scene.scene_id for scene in scenes}
            if missing:
                raise ValueError(f"Unknown scene IDs: {sorted(missing)}")
            scenes = [scene for scene in scenes if scene.scene_id in scene_ids]
        if not scenes:
            raise ValueError("No scenes selected for packing")
        index = _scenes_to_manifest_dict(root, scenes)
        files = [(view[field], tuple(view["full_hw"]), field) for scene in index["scenes"]
                 for view in scene["views"] for field in _PATHS]
        total = len(files)
        progress = PackProgress(total)
        with TemporaryDirectory(prefix=f".{output.name}.", dir=output.parent) as folder:
            temporary = Path(folder) / "data.h5"
            with h5py.File(temporary, "w") as handle:
                fingerprints = _archive_sources(handle, root, files, progress, tile, compression, include_sha256,
                                                workers)
                handle[_METADATA] = json.dumps({"index": index, "fingerprints": fingerprints})
                handle.attrs["sat2world_version"] = _VERSION
            temporary.rename(output)
            progress.show(total, "complete", finished=True)
    print(f"[pack] Wrote {output} ({len(scenes)} scenes, {total} source files)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scene-ids", type=int, nargs="+", help="Pack only these scenes for a small benchmark")
    parser.add_argument("--chunk-side", type=int, default=256)
    parser.add_argument("--compression", choices=("lzf", "gzip", "none"), default="lzf")
    parser.add_argument("--data-index-cache", type=Path, help="Reuse an existing Sat2World TIFF index for this source root")
    parser.add_argument("--workers", type=int, default=1, help="Parallel source readers before the single H5 writer")
    parser.add_argument("--sha256", action="store_true", help="Also hash sources for SHA-256-based training manifests")
    args = parser.parse_args()
    if args.chunk_side < 1 or args.workers < 1:
        parser.error("--chunk-side and --workers must be positive")
    compression = None if args.compression == "none" else args.compression
    pack(args.data_root, args.output, scene_ids=args.scene_ids, tile=args.chunk_side, compression=compression,
         index_cache=args.data_index_cache, include_sha256=args.sha256, workers=args.workers)


if __name__ == "__main__":
    main()
