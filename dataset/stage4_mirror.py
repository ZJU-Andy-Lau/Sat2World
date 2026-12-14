"""Copy a fixed stage-four dataset to node-local storage without changing its run identity."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory


_MARKER = ".sat2world-stage4-mirror.json"
_PATH_FIELDS = ("image_path", "height_path", "rpc_path")


def _source(manifest):
    if manifest.get("validation_enabled"):
        raise ValueError("A stage-four training mirror requires an all-scenes manifest")
    root = Path(manifest["train_root"])
    kind = "sha256" if "source_sha256" in manifest else "stat"
    entries = manifest[f"source_{kind}"]
    identity = hashlib.sha256(json.dumps([str(root), kind, entries], sort_keys=True).encode()).hexdigest()
    return root, kind, entries, {"version": 1, "source_digest": identity}


def _fingerprint(path, kind):
    if kind == "sha256":
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()
    info = path.stat()
    return [info.st_size, info.st_mtime_ns]


def _check_marker(local, marker):
    path = local / _MARKER
    if not path.is_file() or json.loads(path.read_text(encoding="utf-8")) != marker:
        raise ValueError(f"{local} has no matching stage-four mirror. Use python -m scripts.stage4_local_data.")


def use_mirror(sampler, manifest, local_root):
    """Redirect file reads only. Checkpoint and manifest provenance continue to use the original root."""
    source, _, _, marker = _source(manifest)
    local = Path(local_root).resolve(strict=True)
    _check_marker(local, marker)

    def remap(view):
        paths = {field: str(local / Path(getattr(view, field)).relative_to(source)) for field in _PATH_FIELDS}
        return replace(view, **paths)

    for i, (scene, candidates, height, regions, sizes) in enumerate(sampler.scenes):
        views = [remap(view) for view in scene.views]
        by_id = {view.view_id: view for view in views}
        group = None if candidates is None else tuple(by_id[view.view_id] for view in candidates)
        sampler.scenes[i] = (replace(scene, views=views), group, height, regions, sizes)


def build_mirror(manifest, destination, workers):
    """Publish only complete, verified copies. Preserve TIFF sidecars used by GDAL."""
    source, kind, entries, marker = _source(manifest)
    destination = Path(destination).expanduser().resolve()
    if destination == source or source in destination.parents or destination in source.parents:
        raise ValueError("The mirror must have a separate destination outside the source dataset")
    destination.parent.mkdir(parents=True, exist_ok=True)
    folders = {}
    for name, expected in entries.items():
        path = Path(name)
        relative = path.relative_to(source)
        if ".." in relative.parts:
            raise ValueError(f"Invalid manifest path {name}")
        folders.setdefault(relative.parent, {})[relative.name] = expected

    with destination.with_name(destination.name + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if destination.exists():
            _check_marker(destination, marker)
            print(f"[mirror] Already ready at {destination}", flush=True)
            return
        if kind == "stat" and shutil.disk_usage(destination.parent).free < sum(v[0] for v in entries.values()):
            raise OSError(f"Insufficient free space for dataset at {destination.parent}")
        with TemporaryDirectory(prefix=destination.name + ".copy-", dir=destination.parent) as staging:
            partial = Path(staging) / "dataset"
            partial.mkdir()

            def copy_folder(item):
                relative, files = item
                source_dir, local_dir = source / relative, partial / relative
                local_dir.mkdir(parents=True, exist_ok=True)
                for name, expected in files.items():
                    src, dst = source_dir / name, local_dir / name
                    shutil.copy2(src, dst)
                    if _fingerprint(dst, kind) != expected:
                        raise ValueError(f"Source fingerprint changed for {src}")
                rasters = [name for name in files if Path(name).suffix.lower() in (".tif", ".tiff")]
                if rasters:
                    related = {f"{Path(name).stem}{ext}" for name in rasters
                               for ext in (".tfw", ".tifw", ".wld", ".prj")}
                    with os.scandir(source_dir) as neighbours:
                        for entry in neighbours:
                            if entry.name not in files and (entry.name in related or
                                    any(entry.name.startswith(name + ".") for name in rasters)):
                                if entry.is_file():
                                    shutil.copy2(entry.path, local_dir / entry.name)

            with ThreadPoolExecutor(max_workers=workers) as pool:
                for complete, _ in enumerate(pool.map(copy_folder, folders.items()), 1):
                    if complete % 250 == 0:
                        print(f"[mirror] Copied {complete}/{len(folders)} directories", flush=True)
            (partial / _MARKER).write_text(json.dumps(marker), encoding="utf-8")
            partial.rename(destination)
    print(f"[mirror] Ready at {destination} ({len(entries)} files plus sidecars)", flush=True)
