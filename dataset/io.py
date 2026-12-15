"""dataset.io

本文件负责数据集的磁盘扫描、TIFF/RPC 读取与场景级几何归一化参数估计。

关键约定（必须与训练/模型方向一致）：
1. 磁盘上的 `rpc_{scene_id}_{view_id}.txt` 是 GT 已平差 RPC（正确 RPC）。
2. dataset 只负责读取与组织输入/标签，不在此处计算 point_gt 或渲染监督。
3. scene_xy_center / scene_xy_scale 坐标顺序固定为 (y, x)。
"""

from __future__ import annotations

import os
import re
import json
import time
from hashlib import sha256
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Optional, Sequence

import numpy as np
import torch
import torch.distributed as dist

from dataset import h5_data

if TYPE_CHECKING:
    from geometry.rpc import RPCModelParameterTorch


@dataclass(frozen=True)
class ViewRecord:
    """单视角数据记录。

    字段说明：
    - scene_id / view_id: 场景与视图整数 ID。
    - image_path: RGB 影像路径。
    - height_path: 高程真值路径。
    - rpc_path: 该视图 GT 已平差 RPC 路径。
    """

    scene_id: int
    view_id: int
    image_path: str
    height_path: str
    rpc_path: str
    full_hw: tuple[int, int]


@dataclass(frozen=True)
class SceneRecord:
    """单场景数据记录。

    字段说明：
    - scene_id: 场景 ID。
    - views: 按 view_id 升序排列的视图记录列表。
    """

    scene_id: int
    views: list[ViewRecord]


def _match_dir_name(name: str, prefix: str) -> Optional[int]:
    """匹配 `prefix_{id}` 目录命名并返回 id；不匹配返回 None。"""
    m = re.fullmatch(rf"{re.escape(prefix)}_(\d+)", name)
    if m is None:
        return None
    return int(m.group(1))


def _select_unique_file(view_dir: Path, pattern: re.Pattern[str], desc: str) -> Path:
    """在目录中根据正则匹配唯一文件，否则抛出清晰错误。"""
    matches = [p for p in view_dir.iterdir() if p.is_file() and pattern.fullmatch(p.name)]
    if len(matches) == 0:
        raise FileNotFoundError(f"[{desc}] not found in {view_dir}")
    if len(matches) > 1:
        names = ", ".join(sorted(p.name for p in matches))
        raise RuntimeError(f"[{desc}] expected unique match in {view_dir}, but got: {names}")
    return matches[0]


def scan_dataset_root(
    root_dir: str | os.PathLike[str],
    *,
    assume_all_views_same_hw: bool = False,
) -> list[SceneRecord]:
    """扫描数据根目录并构建结构化元信息。

    目录规则（严格校验）：
    - 根目录下为 `scene_{scene_id}`。
    - 场景目录下为 `view_{view_id}`。
    - 每个视图目录中必须存在并命名匹配：
      - `image_{scene_id}_{view_id}.tif`
      - `height_{scene_id}_{view_id}.tif`
      - `rpc_{scene_id}_{view_id}.txt`

    参数:
        root_dir: 数据集根目录（例如 train_data 或 test_data）。
        assume_all_views_same_hw:
            若为 True，则仅在扫描到第一个有效 view 时读取一次 image tif 的 full_hw，
            并将该 HW 复用于整个数据集。该模式要求调用者保证整个数据集中所有视图
            分辨率完全一致；否则 manifest 中记录的 full_hw 将不正确。

    返回:
        scenes: SceneRecord 列表，按 scene_id 升序；每个场景内 views 按 view_id 升序。
    """
    scan_t0 = time.perf_counter()
    scan_t_last = scan_t0

    def _scan_log(stage: str) -> None:
        nonlocal scan_t_last
        now = time.perf_counter()
        print(
            f"[startup][scan_dataset_root] root={root_dir} {stage} | step={now - scan_t_last:.2f}s total={now - scan_t0:.2f}s",
            flush=True,
        )
        scan_t_last = now

    root = Path(root_dir)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Dataset root not found or not a directory: {root}")

    scenes: list[SceneRecord] = []
    scene_dirs: list[tuple[int, Path]] = []
    for p in root.iterdir():
        if not p.is_dir():
            continue
        sid = _match_dir_name(p.name, "scene")
        if sid is not None:
            scene_dirs.append((sid, p))

    scene_dirs.sort(key=lambda x: x[0])
    _scan_log(
        f"scene_dirs_enumerated(num_scene_dirs={len(scene_dirs)}, assume_all_views_same_hw={assume_all_views_same_hw})"
    )
    if len(scene_dirs) == 0:
        raise RuntimeError(f"No scene_* directories found under: {root}")

    shape_probe_total = 0.0
    shape_probe_count = 0
    dataset_full_hw: tuple[int, int] | None = None

    for scene_id, scene_dir in scene_dirs:
        scene_t0 = time.perf_counter()
        view_dirs: list[tuple[int, Path]] = []
        for p in scene_dir.iterdir():
            if not p.is_dir():
                continue
            vid = _match_dir_name(p.name, "view")
            if vid is not None:
                view_dirs.append((vid, p))
        view_dirs.sort(key=lambda x: x[0])

        if len(view_dirs) == 0:
            raise RuntimeError(f"Scene {scene_id} has no valid view_* directories: {scene_dir}")

        views: list[ViewRecord] = []
        for view_id, view_dir in view_dirs:
            image_pat = re.compile(rf"image_{scene_id}_{view_id}\.tif")
            height_pat = re.compile(rf"height_{scene_id}_{view_id}\.tif")
            rpc_pat = re.compile(rf"rpc_{scene_id}_{view_id}\.txt")

            image_path = _select_unique_file(view_dir, image_pat, "image tif")
            height_path = _select_unique_file(view_dir, height_pat, "height tif")
            rpc_path = _select_unique_file(view_dir, rpc_pat, "rpc txt")

            if assume_all_views_same_hw:
                if dataset_full_hw is None:
                    t_shape0 = time.perf_counter()
                    dataset_full_hw = inspect_raster_shape(str(image_path))[:2]
                    shape_probe_total += (time.perf_counter() - t_shape0)
                    shape_probe_count += 1
                full_hw = dataset_full_hw
            else:
                t_shape0 = time.perf_counter()
                full_hw = inspect_raster_shape(str(image_path))[:2]
                shape_probe_total += (time.perf_counter() - t_shape0)
                shape_probe_count += 1

            views.append(
                ViewRecord(
                    scene_id=scene_id,
                    view_id=view_id,
                    image_path=str(image_path),
                    height_path=str(height_path),
                    rpc_path=str(rpc_path),
                    full_hw=full_hw,
                )
            )

        scenes.append(SceneRecord(scene_id=scene_id, views=views))
        _scan_log(
            f"scene_scanned(scene_id={scene_id}, num_views={len(views)}, elapsed={time.perf_counter() - scene_t0:.2f}s)"
        )

    if assume_all_views_same_hw and dataset_full_hw is None:
        raise RuntimeError(f"Failed to infer dataset-wide full_hw from root={root_dir}")

    _scan_log(
        f"scan_done(num_scenes={len(scenes)}, shape_probe_count={shape_probe_count}, "
        f"shape_probe_total={shape_probe_total:.2f}s)"
    )

    return scenes


def _manifest_path(root_dir: str | os.PathLike[str], manifest_name: str = "manifest.json") -> Path:
    return Path(root_dir) / manifest_name


def _scenes_to_manifest_dict(root_dir: str | os.PathLike[str], scenes: Sequence[SceneRecord], version: int = 1) -> dict:
    root = Path(root_dir).absolute()
    root_str = str(root)
    out_scenes = []
    for s in scenes:
        out_views = []
        for v in s.views:
            img_abs = str(Path(v.image_path).absolute())
            hgt_abs = str(Path(v.height_path).absolute())
            rpc_abs = str(Path(v.rpc_path).absolute())
            img_rel = os.path.relpath(img_abs, root_str)
            hgt_rel = os.path.relpath(hgt_abs, root_str)
            rpc_rel = os.path.relpath(rpc_abs, root_str)
            out_views.append(
                {
                    "scene_id": int(v.scene_id),
                    "view_id": int(v.view_id),
                    "image_path": img_rel.replace("\\", "/"),
                    "height_path": hgt_rel.replace("\\", "/"),
                    "rpc_path": rpc_rel.replace("\\", "/"),
                    "full_hw": [int(v.full_hw[0]), int(v.full_hw[1])],
                }
            )
        out_scenes.append({"scene_id": int(s.scene_id), "views": out_views})
    return {
        "manifest_version": int(version),
        "root": root_str,
        "scenes": out_scenes,
    }


def _manifest_dict_to_scenes(root_dir: str | os.PathLike[str], obj: dict) -> list[SceneRecord]:
    if int(obj.get("manifest_version", -1)) != 1:
        raise ValueError(f"Unsupported manifest_version={obj.get('manifest_version')}")
    root = Path(root_dir).absolute()
    scene_objs = obj.get("scenes", None)
    if not isinstance(scene_objs, list):
        raise ValueError("Manifest 'scenes' must be a list")

    scenes: list[SceneRecord] = []
    for s in scene_objs:
        sid = int(s["scene_id"])
        views_raw = s.get("views", None)
        if not isinstance(views_raw, list) or len(views_raw) == 0:
            raise ValueError(f"Scene {sid} has empty/invalid views")
        views: list[ViewRecord] = []
        for v in views_raw:
            full_hw = v.get("full_hw", None)
            if not isinstance(full_hw, (list, tuple)) or len(full_hw) != 2:
                raise ValueError(f"Invalid full_hw for scene={sid}, view={v.get('view_id')}")
            image_path = os.path.normpath(str(root / str(v["image_path"])))
            height_path = os.path.normpath(str(root / str(v["height_path"])))
            rpc_path = os.path.normpath(str(root / str(v["rpc_path"])))
            views.append(
                ViewRecord(
                    scene_id=int(v["scene_id"]),
                    view_id=int(v["view_id"]),
                    image_path=image_path,
                    height_path=height_path,
                    rpc_path=rpc_path,
                    full_hw=(int(full_hw[0]), int(full_hw[1])),
                )
            )
        views.sort(key=lambda x: x.view_id)
        scenes.append(SceneRecord(scene_id=sid, views=views))
    scenes.sort(key=lambda x: x.scene_id)
    return scenes


def _read_manifest(root_dir: str | os.PathLike[str], manifest_name: str = "manifest.json") -> list[SceneRecord]:
    p = _manifest_path(root_dir, manifest_name=manifest_name)
    with p.open("r", encoding="utf-8") as f:
        obj = json.load(f)
    return _manifest_dict_to_scenes(root_dir, obj)


def _read_manifest_payload(root_dir: str | os.PathLike[str], manifest_name: str = "manifest.json") -> dict:
    p = _manifest_path(root_dir, manifest_name=manifest_name)
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def _write_manifest(root_dir: str | os.PathLike[str], scenes: Sequence[SceneRecord], manifest_name: str = "manifest.json") -> None:
    p = _manifest_path(root_dir, manifest_name=manifest_name)
    tmp = p.with_suffix(p.suffix + ".tmp")
    obj = _scenes_to_manifest_dict(root_dir, scenes, version=1)
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    os.replace(tmp, p)


def _scene_index_stamps(root: Path, scenes: Sequence[SceneRecord]) -> dict:
    # Directory stamps catch changes to the scene/view layout or triplet names.
    # RGB file stamps also catch image replacements that can change full_hw.
    paths = {root}
    for scene in scenes:
        for view in scene.views:
            image = Path(view.image_path)
            paths.update((image, image.parent, image.parent.parent))
    stamps = {}
    start = last_progress = time.monotonic()
    for count, path in enumerate(sorted(paths), 1):
        info = path.stat()
        stamps[str(path.relative_to(root))] = [info.st_size, info.st_mtime_ns, info.st_ctime_ns]
        now = time.monotonic()
        if now - last_progress >= 10.:
            print(f"[startup][data-index] checked {count}/{len(paths)} paths ({now - start:.1f}s)", flush=True)
            last_progress = now
    return stamps


def _read_valid_scene_index(root, path, *, previous=None):
    revision = None
    try:
        with path.open(encoding="utf-8") as stream:
            stat = os.fstat(stream.fileno())
            revision = (stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size)
            if revision == previous:
                return None, revision
            payload = json.load(stream)
        scenes = _manifest_dict_to_scenes(root, payload)
        if scenes and payload["root"] == str(root):
            saved_stamps = payload["index_stamps"]
            print(f"[startup][data-index] verifying {path} ({len(saved_stamps)} paths)", flush=True)
            started = time.monotonic()
            if saved_stamps == _scene_index_stamps(root, scenes):
                print(f"[startup][data-index] hit {path} ({len(scenes)} scenes, "
                      f"{time.monotonic() - started:.1f}s validation)", flush=True)
                return scenes, revision
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        pass
    return None, revision


def _scene_index_path(root, cache_dir):
    return Path(cache_dir).expanduser() / f"{sha256(os.fsencode(root)).hexdigest()}.json"


def read_cached_scene_index(root, cache_dir) -> list[SceneRecord]:
    """Read only a previously built index for a dataset explicitly assumed unchanged."""
    path = _scene_index_path(root, cache_dir)
    with path.open(encoding="utf-8") as stream:
        payload = json.load(stream)
    if payload.get("root") != str(root) or "index_stamps" not in payload:
        raise ValueError(f"{path} does not contain an online raster index for {root}")
    return _manifest_dict_to_scenes(root, payload)


def load_or_build_scene_index(root_dir, cache_dir, *, refresh=False) -> list[SceneRecord]:
    """Read the online ENU raster index locally. The trainer owns any rank broadcast."""
    import fcntl

    root = Path(root_dir).expanduser().resolve(strict=True)
    cache = Path(cache_dir).expanduser()
    path = _scene_index_path(root, cache)
    print(f"[startup][data-index] lookup {path} for {root}", flush=True)
    revision = None
    if not refresh:
        # os.replace publishes a complete index, so readers need no writer lock on a hit.
        scenes, revision = _read_valid_scene_index(root, path)
        if scenes is not None:
            return scenes

    cache.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(".lock")
    print(f"[startup][data-index] acquiring rebuild lock {lock_path}", flush=True)
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not refresh:
            # Another process may have published a new index while we waited.
            scenes, _ = _read_valid_scene_index(root, path, previous=revision)
            if scenes is not None:
                return scenes
        reason = "refresh requested" if refresh else "missing, stale or invalid index"
        print(f"[startup][data-index] scanning {root} ({reason})", flush=True)
        scenes = scan_dataset_root(root)
        payload = _scenes_to_manifest_dict(root, scenes)
        payload["index_stamps"] = _scene_index_stamps(root, scenes)
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=cache, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                json.dump(payload, stream, ensure_ascii=False)
                stream.close()
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)
        print(f"[startup][data-index] saved {path} ({len(scenes)} scenes)", flush=True)
        return scenes


def load_or_scan_dataset_root(
    root_dir: str | os.PathLike[str],
    manifest_name: str = "manifest.json",
    *,
    assume_all_views_same_hw: bool = False,
) -> list[SceneRecord]:
    """优先读 manifest；若缺失/损坏则扫描；分布式下仅 rank0 读写并广播结果。"""
    load_t0 = time.perf_counter()
    load_t_last = load_t0

    def _load_log(stage: str, rank: int = 0) -> None:
        nonlocal load_t_last
        if rank != 0:
            return
        now = time.perf_counter()
        print(
            f"[startup][load_or_scan_dataset_root] root={root_dir} {stage} | step={now - load_t_last:.2f}s total={now - load_t0:.2f}s",
            flush=True,
        )
        load_t_last = now

    is_dist = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    if not is_dist:
        try:
            payload = _read_manifest_payload(root_dir, manifest_name=manifest_name)
            scenes = _manifest_dict_to_scenes(root_dir, payload)
            return scenes
        except Exception:
            _load_log(
                f"manifest_read_failed_fallback_scan(assume_all_views_same_hw={assume_all_views_same_hw})"
            )
            scenes = scan_dataset_root(root_dir, assume_all_views_same_hw=assume_all_views_same_hw)
            _load_log(f"scan_finished(num_scenes={len(scenes)})")
            try:
                _write_manifest(root_dir, scenes, manifest_name=manifest_name)
                _load_log("manifest_written")
            except Exception:
                _load_log("manifest_write_failed")
                pass
            return scenes

    rank = dist.get_rank()
    obj_list: list[dict | None] = [None]
    if rank == 0:
        try:
            payload = _read_manifest_payload(root_dir, manifest_name=manifest_name)
            scenes = _manifest_dict_to_scenes(root_dir, payload)
            obj_list[0] = payload
        except Exception:
            _load_log(
                f"manifest_read_failed_fallback_scan(assume_all_views_same_hw={assume_all_views_same_hw})",
                rank=rank,
            )
            scenes = scan_dataset_root(root_dir, assume_all_views_same_hw=assume_all_views_same_hw)
            _load_log(f"scan_finished(num_scenes={len(scenes)})", rank=rank)
            try:
                _write_manifest(root_dir, scenes, manifest_name=manifest_name)
                _load_log("manifest_written", rank=rank)
            except Exception:
                _load_log("manifest_write_failed", rank=rank)
                pass
            # 写失败也不影响：直接使用内存 payload 继续广播。
            pass
        if obj_list[0] is None:
            obj_list[0] = _scenes_to_manifest_dict(root_dir, scenes, version=1)
    dist.broadcast_object_list(obj_list, src=0)
    payload = obj_list[0]
    if payload is None:
        raise RuntimeError("Distributed manifest broadcast failed: received None payload")
    scenes = _manifest_dict_to_scenes(root_dir, payload)
    return scenes


def _read_tif_with_rasterio(path: str) -> tuple[np.ndarray, Optional[float]]:
    """用 rasterio 读取 tif，返回数组与 nodata。"""
    import rasterio

    with rasterio.open(path) as ds:
        arr = ds.read()  # [C,H,W]
        nodata = ds.nodata
    return arr, nodata


def inspect_raster_shape(path: str) -> tuple[int, int, int, str]:
    """读取栅格元信息，返回 (H, W, C, dtype_str)。

    优先使用 rasterio；若失败，则回退到 tifffile 的元信息接口，
    只读取 header/series 信息，不做整图像素读取。
    """
    try:
        import rasterio

        with rasterio.open(path) as ds:
            return int(ds.height), int(ds.width), int(ds.count), str(ds.dtypes[0])
    except Exception:
        import tifffile

        with tifffile.TiffFile(path) as tf:
            if len(tf.series) == 0:
                raise ValueError(f"Empty TIFF series: {path}")
            s = tf.series[0]
            shape = tuple(int(v) for v in s.shape)
            axes = str(getattr(s, "axes", ""))
            dtype_str = str(s.dtype)

        if len(shape) == 2:
            h, w = shape
            c = 1
            return int(h), int(w), int(c), dtype_str

        if len(shape) == 3:
            # 常见 tifffile 轴约定：
            # - YXS / YXC : HWC
            # - SYX / CYX : CHW
            if axes in {"YXS", "YXC"}:
                h, w, c = shape
            elif axes in {"SYX", "CYX"}:
                c, h, w = shape
            else:
                # 保守启发式：若第 0 维很小，视作通道维；否则视作 HWC
                if shape[0] <= 8 and shape[1] > 8 and shape[2] > 8:
                    c, h, w = shape
                else:
                    h, w, c = shape
            return int(h), int(w), int(c), dtype_str

        raise ValueError(f"Unsupported TIFF shape={shape}, axes={axes} for path={path}")


def _normalize_window(window: tuple[int, int, int, int], image_h: int, image_w: int) -> tuple[int, int, int, int]:
    top, left, h, w = [int(v) for v in window]
    if top < 0 or left < 0 or h <= 0 or w <= 0:
        raise ValueError(f"Invalid window={window}")
    if top + h > image_h or left + w > image_w:
        raise ValueError(f"window out of bounds: window={window}, image_hw=({image_h},{image_w})")
    return top, left, h, w


def _read_tif_with_tifffile(path: str) -> tuple[np.ndarray, Optional[float]]:
    """用 tifffile 读取 tif，返回数组与 nodata(None)。"""
    import tifffile

    with tifffile.TiffFile(path) as tif:
        arr = tif.asarray()
        tag = tif.pages[0].tags.get(42113)  # GDAL_NODATA
        nodata = None
        if tag is not None:
            try:
                nodata = float(tag.value)
            except (TypeError, ValueError):
                pass
    return arr, nodata


def _rasterio_mask(dataset, window):
    try:
        return dataset.dataset_mask(window=window) > 0
    except OSError:
        return None


def _read_rasterio_window(dataset, window, include_mask):
    from rasterio.windows import Window

    if window is not None:
        top, left, height, width = _normalize_window(window, int(dataset.height), int(dataset.width))
        window = Window(left, top, width, height)
    arr = dataset.read(window=window)
    return arr, dataset.nodata, _rasterio_mask(dataset, window) if include_mask else None


@contextmanager
def height_tif_handles():
    """Keep search-local rasterio handles open so overlapping reads share GDAL blocks."""
    with ExitStack() as stack:
        handles = {}

        def open_height(path):
            if h5_data.is_h5_path(path):
                return None
            if path not in handles:
                try:
                    import rasterio
                    handles[path] = stack.enter_context(rasterio.open(path))
                except (ImportError, OSError, ValueError):
                    handles[path] = None
            return handles[path]

        yield open_height


def _read_tif(path: str, window: tuple[int, int, int, int] | None = None, *,
              raster=None, include_mask=False) -> tuple[np.ndarray, Optional[float], Optional[np.ndarray]]:
    """Read native pixels from an H5 crop or the original TIFF readers."""
    if h5_data.is_h5_path(path):
        return h5_data.read_window(path, window, include_mask)
    try:
        if raster is not None:
            return _read_rasterio_window(raster, window, include_mask)
        import rasterio

        with rasterio.open(path) as ds:
            return _read_rasterio_window(ds, window, include_mask)
    except Exception as e:
        if not isinstance(e, ImportError):
            print(f"use rasterio error:{e}")
        try:
            arr, nodata = _read_tif_with_tifffile(path)
            if window is not None:
                arr_chw = _to_chw(arr)
                top, left, h, w = _normalize_window(window, int(arr_chw.shape[1]), int(arr_chw.shape[2]))
                arr = arr_chw[:, top : top + h, left : left + w]
            mask = None
            if include_mask:
                # If only the pixel reader failed, rasterio may still supply a dataset mask.
                try:
                    import rasterio
                    from rasterio.windows import Window

                    with rasterio.open(path) as ds:
                        crop = Window(left, top, w, h) if window is not None else None
                        mask = _rasterio_mask(ds, crop)
                except (ImportError, OSError):
                    pass
            return arr, nodata, mask
        except Exception as ee:
            raise ValueError(f"loading image:{path} error: {ee}")


def _to_chw(arr: np.ndarray) -> np.ndarray:
    """将输入数组转换为 CHW 形式。"""
    if arr.ndim == 2:
        return arr[None, ...]
    if arr.ndim != 3:
        raise ValueError(f"Unsupported image ndim={arr.ndim}, expect 2 or 3")

    # 常见情况：rasterio -> CHW；tifffile -> HWC
    if arr.shape[0] <= 8 and arr.shape[1] > 8 and arr.shape[2] > 8:
        return arr
    return np.transpose(arr, (2, 0, 1))


def read_image_tif(
    path: str,
    image_scale_mode: str = "dtype",
    *,
    window: tuple[int, int, int, int] | None = None,
    return_valid_mask: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """读取 RGB 影像 tif 并输出 [3,H,W] float32。

    参数:
        path: tif 路径。
        image_scale_mode: 默认 "dtype"。
            - "dtype": 整型按 dtype 最大值缩放到 [0,1]；浮点保持原值。

    返回:
        image: torch.float32, [3,H,W]。
    """
    arr, nodata, mask = _read_tif(path, window=window, include_mask=return_valid_mask)
    arr = _to_chw(arr)

    if arr.shape[0] == 1:
        arr = np.repeat(arr, 3, axis=0)
    elif arr.shape[0] >= 3:
        arr = arr[:3]
    else:
        raise ValueError(f"Invalid channel number in image: {arr.shape[0]} at {path}")

    if return_valid_mask:
        valid = np.isfinite(arr).all(axis=0)
        if nodata is not None and not np.isnan(nodata):
            valid &= ~(arr == nodata).all(axis=0)
        if mask is not None:
            valid &= mask
        arr = np.where(valid[None], arr, 0)

    if image_scale_mode == "dtype":
        if np.issubdtype(arr.dtype, np.integer):
            maxv = np.iinfo(arr.dtype).max
            if maxv <= 0:
                raise ValueError(f"Invalid integer dtype max value: {arr.dtype}")
            arr = arr.astype(np.float32) / float(maxv)
        else:
            arr = arr.astype(np.float32)
    else:
        raise ValueError(f"Unsupported image_scale_mode: {image_scale_mode}")

    if not np.isfinite(arr).all():
        raise ValueError(f"Image contains NaN/Inf: {path}")

    image = torch.from_numpy(arr).to(torch.float32)
    if return_valid_mask:
        return image, torch.from_numpy(valid)
    return image


def read_height_tif(path: str, *, window: tuple[int, int, int, int] | None = None,
                    raster=None) -> tuple[torch.Tensor, torch.Tensor]:
    """读取高程 tif，返回高程与有效掩码。

    参数:
        path: 高程 tif 路径。

    返回:
        height: float32, [1,H,W]，保留绝对高程值，不做归一化；
                对 NaN/Inf/nodata 无效位置使用“有效像素平均高程”填充。
        valid_mask: float32, [1,H,W]，有效为1，无效为0（后续 loss 可据此屏蔽）。
    """
    arr, nodata, _ = _read_tif(path, window=window, raster=raster)
    arr = _to_chw(arr)

    # 若多通道高程，按约定使用第一个通道。
    h = arr[0].astype(np.float32)

    finite_mask = np.isfinite(h)
    if nodata is None:
        valid = finite_mask
    else:
        if np.isnan(nodata):
            valid = finite_mask & (~np.isnan(h))
        else:
            valid = finite_mask & (h != float(nodata))

    if valid.any():
        mean_h = float(h[valid].mean())
    else:
        mean_h = 0.0
    h = np.where(valid, h, mean_h).astype(np.float32)

    height = torch.from_numpy(h[None, ...]).to(torch.float32)
    valid_mask = torch.from_numpy(valid.astype(np.float32)[None, ...]).to(torch.float32)
    return height, valid_mask


def read_rpc_file(path: str) -> "RPCModelParameterTorch":
    """读取 RPC 文本并返回 RPCModelParameterTorch。

    说明:
        该函数直接复用 geometry.rpc 的 load_rpc，不重复实现 RPC 文本解析逻辑。
    """
    from geometry.rpc import RPCModelParameterTorch, load_rpc

    if h5_data.is_h5_path(path):
        rpc = RPCModelParameterTorch()
        rpc.load_from_text(h5_data.read_rpc_text(path))
        return rpc
    return load_rpc(path, to_gpu=False)


def linesamp_to_raw_xy(
    rpc_obj: "RPCModelParameterTorch",
    line: torch.Tensor,
    samp: torch.Tensor,
    h: torch.Tensor,
) -> torch.Tensor:
    """将像平面 (line,samp,h) 转为 raw 物方 (x,y)（米制）。"""
    x, y = rpc_obj.RPC_LINESAMP2XY(line_in=line, samp_in=samp, h_in=h, output_type="tensor")
    return torch.stack([x, y], dim=-1)


def raw_xy_to_linesamp(
    rpc_obj: "RPCModelParameterTorch",
    x: torch.Tensor,
    y: torch.Tensor,
    h: torch.Tensor,
) -> torch.Tensor:
    """将 raw 物方 (x,y,h) 投影到像平面 (line,samp)。"""
    line, samp = rpc_obj.RPC_XY2LINESAMP(x_in=x, y_in=y, h_in=h, output_type="tensor")
    return torch.stack([line, samp], dim=-1)


def compute_valid_crop_anchor_bbox(
    rpc_obj: "RPCModelParameterTorch",
    full_h: int,
    full_w: int,
    crop_size: int,
    h_anchor: float,
    support_grid_size: int = 3,
) -> tuple[float, float, float, float]:
    """估计某视图合法 crop center 区域在 raw 物方平面的保守 bbox。

    返回 (x_min, x_max, y_min, y_max)。
    """
    if full_h < crop_size or full_w < crop_size:
        raise ValueError(f"full_hw=({full_h},{full_w}) smaller than crop_size={crop_size}")
    if support_grid_size < 2:
        support_grid_size = 2

    half = float(crop_size) * 0.5
    line_min = half
    line_max = float(full_h) - half
    samp_min = half
    samp_max = float(full_w) - half

    line_vec = torch.linspace(line_min, line_max, steps=support_grid_size, device=rpc_obj.device, dtype=torch.double)
    samp_vec = torch.linspace(samp_min, samp_max, steps=support_grid_size, device=rpc_obj.device, dtype=torch.double)
    gl, gs = torch.meshgrid(line_vec, samp_vec, indexing="ij")
    line = gl.reshape(-1)
    samp = gs.reshape(-1)
    h = torch.full_like(line, float(h_anchor), dtype=torch.double, device=rpc_obj.device)
    xy = linesamp_to_raw_xy(rpc_obj, line=line, samp=samp, h=h)  # [N,2], x,y

    x_min = float(xy[:, 0].min().item())
    x_max = float(xy[:, 0].max().item())
    y_min = float(xy[:, 1].min().item())
    y_max = float(xy[:, 1].max().item())
    return x_min, x_max, y_min, y_max


def estimate_scene_xy_center_scale(
    selected_views_rpc_gt: Sequence["RPCModelParameterTorch"],
    selected_image_shapes: Sequence[tuple[int, int]],
    selected_height_ref: Sequence[float] | torch.Tensor,
    *,
    ref_view_idx: int = 0,
    safety_factor: float = 1.05,
    min_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """基于参考视图估计当前 sample 的 scene_xy_center 与 scene_xy_scale（顺序 y,x）。

    算法:
    - 仅对参考视图采样 5 个像素点：中心 + 4角；
    - 在参考视图 h_ref 高度上，调用 RPC_LINESAMP2XY 得到 x,y；
    - center = 均值；
    - scale = 相对 center 的最大绝对偏移 * safety_factor，并下限到 min_scale。

    参数:
        selected_views_rpc_gt: 当前 sample 选中的 GT RPC 列表。
        selected_image_shapes: 每个视图的 (H,W)。
        selected_height_ref: 每个视图的 h_ref。
        safety_factor: 缩放安全系数。
        min_scale: scale 下限。

    返回:
        scene_xy_center: float32, [2]，顺序 (y,x)
        scene_xy_scale: float32, [2]，顺序 (y,x)
    """
    if len(selected_views_rpc_gt) != len(selected_image_shapes):
        raise ValueError("selected_views_rpc_gt and selected_image_shapes length mismatch")

    if torch.is_tensor(selected_height_ref):
        h_refs = selected_height_ref.detach().cpu().tolist()
    else:
        h_refs = list(selected_height_ref)

    if len(h_refs) != len(selected_views_rpc_gt):
        raise ValueError("selected_height_ref length mismatch")

    if not (0 <= int(ref_view_idx) < len(selected_views_rpc_gt)):
        raise ValueError(f"Invalid ref_view_idx={ref_view_idx} for V={len(selected_views_rpc_gt)}")

    rpc_obj = selected_views_rpc_gt[int(ref_view_idx)]
    h, w = selected_image_shapes[int(ref_view_idx)]
    h_ref = h_refs[int(ref_view_idx)]

    pts = torch.tensor(
        [
            [0.5 * (h - 1), 0.5 * (w - 1)],
            [0.0, 0.0],
            [0.0, float(w - 1)],
            [float(h - 1), 0.0],
            [float(h - 1), float(w - 1)],
        ],
        dtype=torch.double,
        device=rpc_obj.device,
    )
    line = pts[:, 0]
    samp = pts[:, 1]
    h_tensor = torch.full((pts.shape[0],), float(h_ref), dtype=torch.double, device=rpc_obj.device)

    x, y = rpc_obj.RPC_LINESAMP2XY(line_in=line, samp_in=samp, h_in=h_tensor, output_type="tensor")
    yx_all = torch.stack([y, x], dim=-1).to(torch.float32).cpu()  # [5,2]

    center = yx_all.mean(dim=0)
    offset = (yx_all - center[None, :]).abs().amax(dim=0)
    scale = torch.clamp(offset * float(safety_factor), min=float(min_scale))
    return center.to(torch.float32), scale.to(torch.float32)


def estimate_scene_latlon_center_scale(
    ref_rpc_gt: "RPCModelParameterTorch",
    image_hw: tuple[int, int],
    h_offset: float | torch.Tensor | None = None,
    *,
    safety_factor: float = 1.05,
    min_scale: float = 1.0e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Estimate raw lat/lon normalization from reference crop corners.

    Four crop-image corners in ``line/samp`` order are inverse-projected through
    the crop-coordinate GT RPC at ``h_offset`` (default: RPC HEIGHT_OFF).  The
    returned tensors are float32 ``[2]`` in ``lat/lon`` order.  This function does
    not use Web Mercator or legacy ``scene_xy_*`` normalization.
    """
    h, w = int(image_hw[0]), int(image_hw[1])
    if h <= 0 or w <= 0:
        raise ValueError(f"image_hw must be positive, got {image_hw}")
    if h_offset is None:
        h_offset = getattr(ref_rpc_gt, "HEIGHT_OFF", 0.0)
    if torch.is_tensor(h_offset):
        h_val = float(h_offset.detach().reshape(-1)[0].item())
    else:
        h_val = float(h_offset)
    pts = torch.tensor(
        [[0.0, 0.0], [0.0, float(w - 1)], [float(h - 1), 0.0], [float(h - 1), float(w - 1)]],
        dtype=torch.double,
        device=ref_rpc_gt.device,
    )
    heights = torch.full((4,), h_val, dtype=torch.double, device=ref_rpc_gt.device)
    lat, lon = ref_rpc_gt.RPC_PHOTO2OBJ(insamp=pts[:, 1], inline=pts[:, 0], inhei=heights, output_type="tensor")
    latlon = torch.stack([lat, lon], dim=-1).to(torch.float32).cpu()
    center = latlon.mean(dim=0)
    scale = (latlon - center[None]).abs().amax(dim=0) * float(safety_factor)
    scale = torch.clamp(scale, min=float(min_scale))
    return center.to(torch.float32), scale.to(torch.float32)
