"""Convert pixel-aligned JAX RGB/XYZ TIFF pairs into Sat2World scene directories."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
from pathlib import Path
import shutil
import tempfile
import time
import warnings

import numpy as np
import rasterio
from rasterio.errors import NotGeoreferencedWarning
from rasterio.windows import Window

from dataset.enu_full_frame import embedded_rpc, indexed_directories
from scripts.phase1_match import atomic_json


def source_pair(directory):
    files = [p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in (".tif", ".tiff")]
    rgb = [p for p in files if "_RGB_" in p.stem.upper()]
    xyz = [p for p in files if "_XYZ_" in p.stem.upper()]
    if len(rgb) != 1 or len(xyz) != 1:
        raise ValueError(f"expected one RGB TIFF and one XYZ TIFF in {directory}, got {len(rgb)} and {len(xyz)}")
    if rgb[0].stem.upper().replace("_RGB_", "_XYZ_") != xyz[0].stem.upper():
        raise ValueError(f"RGB and XYZ names do not describe the same observation: {rgb[0]} and {xyz[0]}")
    return rgb[0], xyz[0]


def raster_files(path):
    yield path
    for suffix in (".msk", ".aux.xml"):
        sidecar = path.with_name(path.name + suffix)
        if sidecar.is_file():
            yield sidecar


def fingerprint(*paths):
    entries = []
    for path in paths:
        for file in raster_files(path):
            stat = file.stat()
            entries.append([str(file.resolve()), stat.st_size, stat.st_mtime_ns])
    return entries


def write_height(src, destination):
    count = 0
    with rasterio.open(destination, "w", driver="GTiff", height=src.height, width=src.width, count=1,
                       dtype="float32", nodata=np.nan, crs=src.crs, transform=src.transform,
                       tiled=True, blockxsize=256, blockysize=256, compress="deflate", predictor=3,
                       BIGTIFF="IF_SAFER") as dst:
        dst.set_band_description(1, "WGS84 ellipsoidal height")
        for row in range(0, src.height, 512):
            for col in range(0, src.width, 512):
                window = Window(col, row, min(512, src.width-col), min(512, src.height-row))
                xyz = src.read(window=window, masked=True)
                valid = ~np.ma.getmaskarray(xyz).any(axis=0) & np.isfinite(xyz.data).all(axis=0)
                height = np.where(valid, xyz.data[2], np.nan).astype(np.float32)
                valid &= np.isfinite(height)
                height[~valid] = np.nan
                dst.write(height, 1, window=window)
                count += int(valid.sum())
    if not count:
        raise ValueError(f"no valid XYZ heights in {src.name}")
    return count


def prepare_view(job, *, output, rgb_mode, resume):
    scene, view, directory = job
    rgb, xyz = source_pair(directory)
    destination = output / f"scene_{scene}" / f"view_{view}"
    stem = f"{scene}_{view}"
    names = {"image": f"image_{stem}.tif", "height": f"height_{stem}.tif", "rpc": f"rpc_{stem}.txt"}
    marker = destination / "prepared.json"
    provenance = {"source_scene": directory.parent.name, "source_view": directory.name,
                  "scene_id": scene, "view_id": view, "rgb": str(rgb), "xyz": str(xyz),
                  "sources": fingerprint(rgb, xyz), "rgb_mode": rgb_mode, "files": names}
    if destination.exists():
        if resume and marker.is_file():
            previous = json.loads(marker.read_text())
            if (all(previous.get(key) == value for key, value in provenance.items())
                    and all((destination / name).is_file() for name in names.values())):
                return previous, True
        raise FileExistsError(f"existing output cannot be reused: {destination}; use a new output or matching --resume")

    with tempfile.TemporaryDirectory(prefix=f".view_{view}_", dir=destination.parent) as temp:
        staging = Path(temp)
        with rasterio.open(rgb) as image, rasterio.open(xyz) as points:
            if image.count < 3 or points.count != 3 or image.shape != points.shape:
                raise ValueError(f"invalid RGB/XYZ dimensions in {directory}: "
                                 f"RGB {(image.count, *image.shape)}, XYZ {(points.count, *points.shape)}")
            try:
                rpc = embedded_rpc(image.tags(ns="RPC"))
            except (KeyError, ValueError) as exc:
                raise ValueError(f"missing or invalid embedded RPC in {rgb}: {exc}") from exc
            provenance["height"], provenance["width"] = image.shape
            provenance["valid_height_pixels"] = write_height(points, staging / names["height"])
        (staging / names["rpc"]).write_text(rpc, encoding="utf-8")
        for source in raster_files(rgb):
            target = staging / (names["image"] + source.name[len(rgb.name):])
            if rgb_mode == "symlink":
                target.symlink_to(source.resolve())
            else:
                shutil.copy2(source, target)
        atomic_json(staging / "prepared.json", provenance)
        staging.rename(destination)
    return provenance, False


def prepare_dataset(root, output, *, rgb_mode="copy", workers=2, resume=False):
    root, output = Path(root).resolve(strict=True), Path(output).resolve()
    if root == output:
        raise ValueError("input and output must be different directories")
    if workers < 1:
        raise ValueError("workers must be positive")
    scenes = indexed_directories(root, "scene")
    if not scenes:
        raise ValueError(f"no scene directories found in {root}")
    jobs = []
    for scene, folder in scenes.items():
        views = indexed_directories(folder, "view")
        if not views:
            raise ValueError(f"no view directories found in {folder}")
        jobs.extend((scene, view, directory) for view, directory in views.items())
    output.mkdir(parents=True, exist_ok=True)
    if not resume and any(output.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output}; use --resume or a new directory")
    for scene in scenes:
        (output / f"scene_{scene}").mkdir(exist_ok=True)
    results = []
    start = time.monotonic()
    convert = partial(prepare_view, output=output, rgb_mode=rgb_mode, resume=resume)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for record, reused in pool.map(convert, jobs):
            results.append(record)
            print(f"[prepare] {len(results)}/{len(jobs)} scene={record['scene_id']} view={record['view_id']} "
                  f"{'reused' if reused else 'saved'} ({time.monotonic()-start:.1f}s)", flush=True)
    manifest = {"version": 1, "source_root": str(root), "rgb_mode": rgb_mode,
                "height_datum": "WGS84 ellipsoidal metres (source XYZ band 3)",
                "num_scenes": len(scenes), "num_views": len(results), "views": results}
    atomic_json(output / "manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rgb-mode", choices=("copy", "symlink"), default="copy",
                        help="Copy original RGB TIFFs or link them in the prepared directory")
    parser.add_argument("--workers", type=int, default=2, help="Parallel conversion workers")
    parser.add_argument("--resume", action="store_true", help="Reuse complete conversions of unchanged source files")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)
    manifest = prepare_dataset(args.input, args.output, rgb_mode=args.rgb_mode, workers=args.workers,
                               resume=args.resume)
    print(f"[done] {manifest['num_scenes']} scenes, {manifest['num_views']} views: {args.output / 'manifest.json'}")


if __name__ == "__main__":
    main()
