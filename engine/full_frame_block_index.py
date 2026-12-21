"""Locate per-window height exports on the original satellite images."""

from collections import defaultdict

import cv2
import numpy as np
from PIL import Image

from dataset.io import read_image_tif


_COLORS = ((255, 215, 0), (0, 235, 255), (255, 100, 185), (90, 255, 90),
           (255, 140, 55), (150, 155, 255), (255, 85, 85), (80, 210, 170))
_FONT = cv2.FONT_HERSHEY_SIMPLEX


def _label_panels(entries, max_width, max_height, font, thickness, pad):
    """Combine identical window footprints, preserving every block code."""
    line_height = cv2.getTextSize("000000", _FONT, font, thickness)[0][1] + 2*pad
    max_lines = max(1, (max_height-2*pad)//line_height)
    lines, line = [], ""
    for block, status in entries:
        suffix = " (R)" if status == "rejected" else " (X)" if status == "not_encoded" else ""
        code = block.removeprefix("block_") + suffix
        candidate = f"{line} / {code}" if line else code
        if line and cv2.getTextSize(candidate, _FONT, font, thickness)[0][0] > max_width-2*pad:
            lines.append(line)
            line = code
        else:
            line = candidate
    if line:
        lines.append(line)
    for start in range(0, len(lines), max_lines):
        panel = lines[start:start+max_lines]
        width = max(cv2.getTextSize(text, _FONT, font, thickness)[0][0] for text in panel)+2*pad
        height = len(panel)*line_height+2*pad
        yield panel, width, height, line_height


def _coordinates(start, length, extent, limit, pad):
    # Prefer labels inside the actual window. On a very small source the panel
    # may need to start at the image edge.
    lo = min(max(0, start+pad), max(0, limit-extent))
    hi = min(limit-extent, start+length-extent-pad)
    if hi <= lo:
        return [lo]
    return list(dict.fromkeys([*range(lo, hi+1, extent+pad), hi]))


def _layout(windows, hw, font, thickness, pad):
    """Place non-overlapping labels; exceptionally dense views get extra pages."""
    height, width = hw
    pages = [[]]
    for index, (window, entries) in enumerate(sorted(windows.items())):
        top, left, h, w = window
        color = _COLORS[index % len(_COLORS)]
        for lines, pw, ph, line_height in _label_panels(entries, w, h, font, thickness, pad):
            xs = _coordinates(left, w, pw, width, pad)
            ys = _coordinates(top, h, ph, height, pad)
            positions = [(x, y, x+pw, y+ph) for y in ys for x in xs]
            for page in pages:
                rect = next((r for r in positions if all(
                    r[2]+pad <= p[2][0] or r[0] >= p[2][2]+pad or
                    r[3]+pad <= p[2][1] or r[1] >= p[2][3]+pad for p in page)), None)
                if rect is not None:
                    break
            else:
                page, rect = [], positions[0]
                pages.append(page)
            page.append((window, color, rect, lines, line_height))
    return pages


def export_block_overviews(root, views, blocks):
    """Draw the exact source windows and their block identifiers at native size."""
    windows = {i: defaultdict(list) for i in views}
    for block in blocks:
        for view in block["views"]:
            i = view["view_id"]
            window = tuple(view["window_rc_hw"])
            top, left, h, w = window
            ih, iw = views[i].full_hw
            if not (0 <= top < top+h <= ih and 0 <= left < left+w <= iw):
                raise ValueError(f"invalid window for {block['block_id']} view {i}: {window}")
            windows[i][window].append((block["block_id"], block["status"]))

    overview_dir = root/"overviews"
    overview_dir.mkdir(parents=True, exist_ok=True)
    overviews = {}
    for i, view in views.items():
        rgb, _ = read_image_tif(view.image_path, return_valid_mask=True)
        rgb = np.clip(rgb.permute(1, 2, 0).numpy()*255+.5, 0, 255).astype(np.uint8)
        if tuple(rgb.shape[:2]) != tuple(view.full_hw):
            raise ValueError(f"RGB shape differs from window index for view {i}")
        side = max(view.full_hw)
        font = max(.5, min(1.25, .7*side/2048))
        thickness = max(1, round(2*font))
        width = max(2, min(8, round(side*.002)))
        pad = max(4, width+1)
        pages = _layout(windows[i], view.full_hw, font, thickness, pad)
        filenames = []
        for number, page in enumerate(pages, 1):
            image = rgb.copy()
            for (r, c, h, w), color, _, _, _ in page:
                cv2.rectangle(image, (c, r), (c+w-1, r+h-1), (0, 0, 0), width+2, cv2.LINE_AA)
                cv2.rectangle(image, (c, r), (c+w-1, r+h-1), color, width, cv2.LINE_AA)
            for _, color, (x, y, x1, y1), lines, line_height in page:
                cv2.rectangle(image, (x, y), (x1-1, y1-1), (18, 18, 18), -1)
                cv2.rectangle(image, (x, y), (x1-1, y1-1), color, width, cv2.LINE_AA)
                for k, line in enumerate(lines):
                    cv2.putText(image, line, (x+pad, y+pad+(k+1)*line_height-pad), _FONT,
                                font, (255, 255, 255), thickness, cv2.LINE_AA)
            if not page:
                cv2.putText(image, "No planned blocks", (pad, 3*pad), _FONT,
                            font, (255, 255, 255), thickness, cv2.LINE_AA)
            suffix = "" if number == 1 else f"_page_{number:03d}"
            name = f"view_{i}_blocks{suffix}.png"
            Image.fromarray(image).save(overview_dir/name)
            filenames.append(f"overviews/{name}")
        for path in overview_dir.glob(f"view_{i}_blocks_page_*.png"):
            if f"overviews/{path.name}" not in filenames:
                path.unlink()
        overviews[str(i)] = filenames
    return overviews
