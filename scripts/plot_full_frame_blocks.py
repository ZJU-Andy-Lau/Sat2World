"""Generate block-location images for already completed full-frame tests."""

import argparse
import json
from pathlib import Path

from dataset.enu_full_frame import indexed_directories, read_views
from engine.full_frame_block_index import export_block_overviews
from geometry.phase1_geometry import SIZE
from scripts.phase1_match import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inference-dir", type=Path, nargs="+", required=True,
                        help="One or more existing scene or dataset output directories")
    parser.add_argument("--input", type=Path, help="Override the original input dataset root if it has moved")
    args = parser.parse_args()
    for directory in args.inference_dir:
        scenes = [directory] if (directory/"run.json").is_file() else list(indexed_directories(directory, "scene").values())
        if not scenes:
            raise ValueError(f"no full-frame runs under {directory}")
        for scene in scenes:
            run = json.loads((scene/"run.json").read_text())["args"]
            root = scene/"geometry"/"blocks"
            index_path = root/"index.json"
            index = json.loads(index_path.read_text())
            views = read_views(args.input or Path(run["input"]), run["scene_id"], scene)
            views = {i: view for i, view in views.items() if i not in run.get("holdout", []) and min(view.full_hw) >= SIZE}
            index["overview_images"] = export_block_overviews(root, views, index["blocks"])
            atomic_json(index_path, index)
            print(f"[blocks] {root/'overviews'}", flush=True)


if __name__ == "__main__":
    main()
