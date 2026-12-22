from __future__ import annotations

import argparse
import fnmatch
import json
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

from subspace import MoeSubspace

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ROOT / "test"
ASSETS = ROOT / "clean"
OUTPUTS = ROOT / "output"
OVERRIDES_FILE = TARGETS / "overrides.json"

BASE_CANVAS = (256, 282)
DOC_CANVAS = (348, 503)
DOC_BASE_OFFSET = (45, 22)
CANVAS = DOC_CANVAS
DOC_PAD = (0, 0)

MIN_SAT = 60
MIN_LIGHT = 25
MAX_LIGHT = 235

BANGS_COVERAGE_MIN = 0.20

HAIR_OPTIONS = ("short straight", "short curly", "long straight")
EYE_OPTIONS = ("round normal", "round half", "square normal", "square half", "closed")
EXPRESSION_OPTIONS = ("neutral", "smile", "happy", "sad")

HEAD_SHOULDER_RATIO = 0.8

KIT_3PER4_DIRECTION = "left"


def normalise_expression(value: object) -> str:
    if value in (None, "", "normal"):
        return "neutral"
    if value in EXPRESSION_OPTIONS:
        return str(value)
    return "neutral"


def base_origin() -> tuple[int, int]:
    return DOC_BASE_OFFSET[0] + DOC_PAD[0], DOC_BASE_OFFSET[1] + DOC_PAD[1]


def shifted_polygon(points: tuple[tuple[int, int], ...]) -> tuple[tuple[int, int], ...]:
    ox, oy = base_origin()
    return tuple((x + ox, y + oy) for x, y in points)


def clamp(value: float, low: float, high: float) -> float:
    return float(max(low, min(high, value)))


def composite_at(canvas: Image.Image, part: Image.Image, x: int, y: int) -> None:
    if x < 0:
        part = part.crop((-x, 0, part.width, part.height))
        x = 0
    if y < 0:
        part = part.crop((0, -y, part.width, part.height))
        y = 0
    canvas.alpha_composite(part, dest=(x, y))


def load_asset(folder: Path, *names: str) -> Image.Image:
    for name in names:
        path = folder / name
        if path.exists():
            return Image.open(path).convert("RGBA")
    raise FileNotFoundError(f"None of {names} found in {folder}")


def to_canvas(layer: Image.Image, x: int = 0, y: int = 0) -> Image.Image:
    canvas = Image.new("RGBA", CANVAS, (0, 0, 0, 0))
    on_base = layer.width <= BASE_CANVAS[0] and layer.height <= BASE_CANVAS[1]
    if on_base:
        x += DOC_BASE_OFFSET[0] + DOC_PAD[0]
        y += DOC_BASE_OFFSET[1] + DOC_PAD[1]
    else:
        x += DOC_PAD[0]
        y += DOC_PAD[1]
    composite_at(canvas, layer, x, y)
    return canvas


def composite_layers(layers: list[Image.Image]) -> Image.Image:
    out = Image.new("RGBA", CANVAS, (0, 0, 0, 0))
    for layer in layers:
        out.alpha_composite(layer)
    return out


def content_bbox(image: Image.Image, threshold: int = 20) -> tuple[int, int, int, int] | None:
    alpha = np.asarray(image.getchannel("A"))
    ys, xs = np.nonzero(alpha > threshold)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _drop_specks(image: Image.Image, min_area: int = 16) -> Image.Image:
    rgba = np.asarray(image.convert("RGBA")).copy()
    alpha = rgba[:, :, 3]
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (alpha > 0).astype(np.uint8), 8)
    for i in range(1, count):
        if int(stats[i, cv2.CC_STAT_AREA]) < min_area:
            rgba[:, :, 3][labels == i] = 0
    return Image.fromarray(rgba, "RGBA")


def eye_layer_offset(reference: Image.Image, layer: Image.Image) -> tuple[int, int]:
    if layer.width >= BASE_CANVAS[0] and layer.height >= 256:
        return 0, 0
    ref_box, layer_box = content_bbox(reference), content_bbox(layer)
    if ref_box is None or layer_box is None:
        return 0, 0
    ref_cx = (ref_box[0] + ref_box[2]) / 2
    layer_cx = (layer_box[0] + layer_box[2]) / 2
    return round(ref_cx - layer_cx), ref_box[3] - layer_box[3]


def warp_rgba(image: Image.Image, matrix: np.ndarray, size: tuple[int, int]) -> Image.Image:
    rgba = np.asarray(image.convert("RGBA")).astype(np.float32) / 255.0
    rgba[..., :3] *= rgba[..., 3:]
    warped = cv2.warpAffine(
        rgba, matrix, size, flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0),
    )
    alpha = np.clip(warped[..., 3:], 0.0, 1.0)
    rgb = np.where(alpha > 1e-4, warped[..., :3] / np.maximum(alpha, 1e-4), 0.0)
    out = np.clip(np.dstack([rgb, alpha]) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return Image.fromarray(out, "RGBA")


def similarity_matrix(src_point: tuple[float, float], dst_point: tuple[float, float], scale: float) -> np.ndarray:
    linear = np.array([[scale, 0.0], [0.0, scale]], dtype=np.float64)
    translation = np.asarray(dst_point, dtype=np.float64) - linear @ np.asarray(src_point, dtype=np.float64)
    return np.column_stack((linear, translation)).astype(np.float32)


def prepare_source(path: Path) -> Image.Image:
    rgba = np.asarray(Image.open(path).convert("RGBA")).copy()
    alpha = rgba[:, :, 3]
    rgb = rgba[:, :, :3].astype(np.int32)
    if (alpha > 20).mean() > 0.95:
        border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
        if np.median(border.min(axis=1)) > 235:
            near_white = (rgb.min(axis=2) > 235).astype(np.uint8)
            count, labels = cv2.connectedComponents(near_white, 4)
            edge_labels = set(np.unique(np.concatenate(
                [labels[0], labels[-1], labels[:, 0], labels[:, -1]]))) - {0}
            bg = np.isin(labels, list(edge_labels))
            rgba[:, :, 3][bg] = 0
    return Image.fromarray(rgba, "RGBA")


def foreground_mask(rgba: np.ndarray) -> np.ndarray:
    return rgba[:, :, 3] > 20


def skin_mask(rgba: np.ndarray) -> np.ndarray:
    rgb = rgba[:, :, :3]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue, sat, val = (hsv[:, :, i].astype(np.int32) for i in range(3))
    warm = (hue < 32) | (hue > 163)
    return (
        (rgba[:, :, 3] > 128)
        & warm & (sat > 18) & (sat < 112)
        & (val > 168)
    )


def face_box(rgba: np.ndarray) -> tuple[int, int, int, int] | None:
    mask = skin_mask(rgba).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    h_img, w_img = rgba.shape[:2]
    fg = foreground_mask(rgba)
    fy_idx, fx_idx = np.nonzero(fg)
    fg_cx = (float(fx_idx.min()) + float(fx_idx.max())) / 2.0 if len(fx_idx) else w_img / 2.0
    candidates = []
    for i in range(1, count):
        area = int(stats[i, cv2.CC_STAT_AREA])
        x, y, w, h = (int(stats[i, j]) for j in range(4))
        if area < 250 or y > 0.52 * h_img or w < 0.06 * w_img or h < 0.05 * h_img:
            continue
        aspect_bonus = 1.0 if 0.4 < h / max(w, 1) < 2.0 else 0.4
        cx = x + w / 2.0
        centre_bonus = max(0.25, 1.0 - abs(cx - fg_cx) / max(0.25 * w_img, 1.0))
        top_bonus = max(0.25, 1.0 - y / max(0.60 * h_img, 1.0))
        candidates.append((area * aspect_bonus * centre_bonus * top_bonus, x, y, w, h))
    if not candidates:
        return None
    candidates.sort(key=lambda item: -item[0])
    return tuple(candidates[0][1:])


def _central_run_span(row: np.ndarray, center_x: int) -> tuple[int, int] | None:
    idx = np.nonzero(row)[0]
    if idx.size == 0:
        return None
    runs = [(int(p[0]), int(p[-1])) for p in np.split(idx, np.nonzero(np.diff(idx) > 1)[0] + 1)]
    return min(runs, key=lambda run: 0 if run[0] <= center_x <= run[1]
               else min(abs(run[0] - center_x), abs(run[1] - center_x)))


@dataclass
class HeadGeometry:
    top: float
    center_x: float
    width: float
    face: tuple[int, int, int, int]
    chin_y: float
    view: str
    shoulder_width: float = 0.0
    direction: str = "front"
    target_width: float = 0.0
    shift_x: float = 0.0


def _head_silhouette_center(fg: np.ndarray, top: float, chin_y: float) -> float:
    y0, y1 = max(0, int(top)), min(fg.shape[0], int(chin_y))
    left, right = None, None
    for y in range(y0, y1):
        row = np.nonzero(fg[y])[0]
        if row.size:
            lo, hi = int(row.min()), int(row.max())
            left = lo if left is None else min(left, lo)
            right = hi if right is None else max(right, hi)
    if left is None:
        return -1.0
    return (left + right) / 2.0


def detect_head_direction(fg: np.ndarray, top: float, chin_y: float,
                          face_center_x: float, view: str) -> str:
    if view != "3per4":
        return "front"
    sil = _head_silhouette_center(fg, top, chin_y)
    if sil < 0:
        return KIT_3PER4_DIRECTION
    return "right" if face_center_x > sil else "left"


def measure_shoulder_width(fg: np.ndarray, chin_y: float, head_h: float) -> float:
    h = fg.shape[0]
    full_hi = int(round(chin_y + 0.55 * head_h))
    if full_hi > h - 1:
        return 0.0
    lo = int(round(chin_y + 0.20 * head_h))
    hi = full_hi
    if hi < lo:
        return 0.0
    widths = []
    for y in range(lo, hi + 1):
        xs = np.nonzero(fg[y])[0]
        if xs.size:
            widths.append(int(xs.max() - xs.min() + 1))
    if not widths:
        return 0.0
    return float(np.percentile(widths, 80))


def target_head_width(geom: HeadGeometry) -> float:
    if geom.target_width > 0:
        return geom.target_width
    if geom.shoulder_width > 0:
        shoulders = min(geom.shoulder_width, 1.25 * geom.width)
        return HEAD_SHOULDER_RATIO * shoulders
    return HEAD_SHOULDER_RATIO * geom.width


def locate_head(rgba: np.ndarray) -> HeadGeometry:
    fg = foreground_mask(rgba)
    ys, xs = np.nonzero(fg)
    if len(ys) == 0:
        raise ValueError("Image has no foreground pixels")
    rows = np.nonzero(fg.sum(axis=1) >= 3)[0]
    top = float(rows.min() if len(rows) else ys.min())

    box = face_box(rgba)
    if box is None:
        cx = (float(xs.min()) + float(xs.max())) / 2
        width = float(xs.max() - xs.min() + 1)
        chin = top + width * 1.1
        view = "front"
        shoulder = measure_shoulder_width(fg, chin, max(chin - top, 1.0))
        return HeadGeometry(top, cx, width, (int(cx), int(top), int(width), int(width)),
                            chin, view, shoulder)

    fx, fy, fw, fh = box
    center_x = fx + fw / 2.0
    chin_y = float(fy + fh)

    y_end = int(min(rgba.shape[0], fy + 0.85 * fh))
    widths = []
    for y in range(int(top), max(int(top) + 1, y_end)):
        run = _central_run_span(fg[y], int(round(center_x)))
        if run is not None:
            widths.append(run[1] - run[0] + 1)
    head_width = float(max(widths)) if widths else float(fw)

    sil_cx = _head_silhouette_center(fg, top, chin_y)
    face_off = abs(center_x - sil_cx) / max(head_width, 1.0) if sil_cx >= 0 else 0.0
    ratio = fw / max(head_width, 1.0)
    tall = fh / max(fw, 1)
    view = "3per4" if (
        ratio < 0.36
        or (ratio < 0.50 and face_off > 0.14)
        or (ratio < 0.55 and tall < 1.10 and face_off > 0.08)
        or (tall > 1.55 and face_off > 0.15)
    ) else "front"
    shoulder = measure_shoulder_width(fg, chin_y, max(chin_y - top, 1.0))
    direction = detect_head_direction(fg, top, chin_y, center_x, view)
    return HeadGeometry(top, center_x, head_width, box, chin_y, view, shoulder, direction)


def _face_layers() -> tuple[Image.Image, Image.Image]:
    folder = ASSETS / "front"
    face = load_asset(folder, "head.png")
    hairline_mask = Image.new("L", CANVAS, 0)
    ImageDraw.Draw(hairline_mask).polygon(
        shifted_polygon((
            (0, 150), (25, 136), (45, 122), (66, 111), (88, 104),
            (112, 101), (137, 101), (160, 105), (180, 114), (198, 129),
            (225, 141), (255, 150), (255, 255), (0, 255),
        )), fill=255,
    )
    hairline_mask = hairline_mask.filter(ImageFilter.GaussianBlur(radius=0.8))
    return face, hairline_mask


@lru_cache(maxsize=None)
def _cached_face_assets() -> tuple[Image.Image, Image.Image]:
    return _face_layers()


def _hair_names(hair: str, bangs: bool) -> tuple[str, ...]:
    suffix = "bangs" if bangs else "no bangs"
    return (f"hair {hair} {suffix}.png", f"hair {hair}.png", f"hair {hair} .png")


def _has_hair(folder: Path, hair: str) -> bool:
    return any((folder / name).exists()
               for name in _hair_names(hair, True) + _hair_names(hair, False))


def assemble_kit(view: str, hair: str, eyes: str, bangs: bool,
                 expression: str | None) -> list[tuple[str, Image.Image]]:
    folder = ASSETS / view
    if view == "front":
        face_raw, hairline_mask = _cached_face_assets()
        face = to_canvas(face_raw)
        face.putalpha(ImageChops.multiply(face.getchannel("A"), hairline_mask))
    else:
        face = to_canvas(load_asset(folder, "head.png"))

    back = to_canvas(load_asset(folder, "back.png"))
    side_source = load_asset(folder, *_hair_names(hair, bangs))
    side_hair = to_canvas(side_source)
    eyes_source = load_asset(folder, f"eye {eyes}.png", f"eye {eyes} .png")
    eye_reference = load_asset(folder, "eye round normal.png")
    eye_layer = to_canvas(eyes_source, *eye_layer_offset(eye_reference, eyes_source))

    side_on_base = (side_source.width <= BASE_CANVAS[0]
                    and side_source.height <= BASE_CANVAS[1])
    layers: list[tuple[str, Image.Image]] = [("back", back)]
    if view == "3per4":
        if side_on_base:
            layers.extend([("face", face), ("eyes", eye_layer), ("side_hair", side_hair)])
        else:
            layers.extend([("side_hair", side_hair), ("face", face), ("eyes", eye_layer)])
    else:
        layers.extend([("face", face), ("side_hair", side_hair), ("eyes", eye_layer)])
    if bangs:
        fringe_source = load_asset(folder, "bangs.png")
        if fringe_source.width > CANVAS[0]:
            fringe_source = fringe_source.crop((0, 0, CANVAS[0], fringe_source.height))
        layers.append(("bangs", to_canvas(fringe_source)))
    else:
        fringe_source = _drop_specks(load_asset(folder, "no bangs.png"))
        layers.append(("no_bangs", to_canvas(fringe_source)))
    expression = normalise_expression(expression)
    expression_layer = load_asset(folder, f"{expression}.png", "neutral.png", "normal.png", "smile.png")
    layers.append(("expression", to_canvas(expression_layer)))
    return layers


def kit_anchor_and_width(layers: list[tuple[str, Image.Image]], view: str) -> tuple[tuple[float, float], float]:
    boxes = [content_bbox(layer) for _, layer in layers]
    boxes = [box for box in boxes if box is not None]
    top = min(box[1] for box in boxes)
    cutoff = int(round(_chin_in_canonical(view)))
    lefts, rights = [], []
    for _, layer in layers:
        alpha = np.asarray(layer.getchannel("A"))[:cutoff + 1]
        ys, xs = np.nonzero(alpha > 20)
        if len(xs):
            lefts.append(int(xs.min()))
            rights.append(int(xs.max()) + 1)
    width = float(max(rights) - min(lefts))
    return (float(base_origin()[0] + BASE_CANVAS[0] / 2.0), float(top)), width


def kit_silhouette_center(layers: list[tuple[str, Image.Image]], view: str) -> float:
    cutoff = int(round(_chin_in_canonical(view)))
    lefts, rights = [], []
    for _, layer in layers:
        alpha = np.asarray(layer.getchannel("A"))[:cutoff + 1]
        ys, xs = np.nonzero(alpha > 20)
        if len(xs):
            lefts.append(int(xs.min()))
            rights.append(int(xs.max()) + 1)
    return (min(lefts) + max(rights)) / 2.0


def target_silhouette_center(fg: np.ndarray, geom: HeadGeometry) -> float:
    window = np.zeros_like(fg)
    x0 = max(0, int(geom.center_x - geom.width))
    x1 = min(fg.shape[1], int(geom.center_x + geom.width))
    window[:, x0:x1] = fg[:, x0:x1]
    c = _head_silhouette_center(window, geom.top, geom.chin_y)
    return geom.center_x if c < 0 else c


def _hair_pixels(rgba: np.ndarray, fg: np.ndarray, geom: HeadGeometry) -> np.ndarray:
    rgb = rgba[:, :, :3]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue, sat, val = (hsv[:, :, i].astype(np.int32) for i in range(3))
    yy, xx = np.indices(fg.shape)
    fx, fy, fw, fh = geom.face
    in_head = (yy >= geom.top) & (yy <= fy + fh)
    skin = skin_mask(rgba)
    return fg & in_head & (~skin) & (sat > 45) & (val > 35)


def _hair_extends_below_chin(rgba: np.ndarray, fg: np.ndarray, geom: HeadGeometry) -> bool:
    hls = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2HLS)
    hair_hls = target_hair_color(rgba, fg, geom)
    hue = hls[:, :, 0].astype(np.int32)
    light, sat = hls[:, :, 1].astype(np.int32), hls[:, :, 2].astype(np.int32)
    hue_dist = np.abs(hue - hair_hls[0])
    hue_dist = np.minimum(hue_dist, 180 - hue_dist)
    mask = (fg & (~skin_mask(rgba)) & (sat > 40) & (light > 25) & (light < 235)
            & (hue_dist < 14) & (np.abs(light - float(hair_hls[1])) < 70))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    head_h = max(geom.chin_y - geom.top, 1.0)
    band_row = int(geom.chin_y + 0.15 * head_h)
    _, _, fw, fh = geom.face
    torso = (slice(max(0, int(geom.chin_y + 0.5 * fh)), max(0, int(geom.chin_y + fh))),
             slice(max(0, int(geom.center_x - 0.15 * fw)), max(0, int(geom.center_x + 0.15 * fw))))
    for i in range(1, count):
        x, y, w, h, area = (int(stats[i, j]) for j in range(5))
        if area < 200 or y >= geom.chin_y:
            continue
        if x + w < geom.center_x - geom.width * 0.8 or x > geom.center_x + geom.width * 0.8:
            continue
        if y + h - geom.chin_y <= 0.20 * head_h:
            continue
        middle = labels[torso] == i
        if middle.size and middle.mean() > 0.4:
            continue
        if band_row < labels.shape[0]:
            run = np.nonzero(labels[band_row] == i)[0]
            if run.size == 0 or (run.max() - run.min() + 1) < 0.25 * geom.width:
                continue
        return True
    return False


def classify_hair(rgba: np.ndarray, fg: np.ndarray, geom: HeadGeometry) -> tuple[str, float]:
    hair = _hair_pixels(rgba, fg, geom)
    gray = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    core = cv2.erode(hair.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    if core.sum() < 20:
        core = hair
    ratio = 1.0
    if core.sum() != 0:
        ratio = float(np.abs(gx[core]).mean() / max(np.abs(gy[core]).mean(), 1e-3))
    if ratio < 1.15:
        return "short curly", ratio
    if _hair_extends_below_chin(rgba, fg, geom):
        return "long straight", ratio
    return "short straight", ratio


def classify_bangs(rgba: np.ndarray, fg: np.ndarray, geom: HeadGeometry) -> tuple[bool, float]:
    fx, fy, fw, fh = geom.face
    h, w = fg.shape
    band = np.zeros_like(fg)
    x0, x1 = int(fx + 0.25 * fw), int(fx + 0.75 * fw)
    y0, y1 = int(fy), int(min(h, fy + 0.25 * fh))
    band[y0:y1, x0:x1] = True
    hair = _hair_pixels(rgba, fg, geom)
    coverage = float((hair & band).sum() / max(band.sum(), 1))
    return coverage > BANGS_COVERAGE_MIN, coverage


def classify_eyes(rgba: np.ndarray, geom: HeadGeometry) -> tuple[str, dict[str, float]]:
    fx, fy, fw, fh = geom.face
    fallback = {"span": 0.0, "aspect": 0.0, "fill": 0.0, "pixels": 0.0}
    if fw <= 0 or fh <= 0:
        return "round normal", fallback
    h, w = rgba.shape[:2]
    skin = skin_mask(rgba)
    hls = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2HLS).astype(np.float32)
    hue, light, sat = hls[:, :, 0], hls[:, :, 1], hls[:, :, 2]

    try:
        skin_hls = target_skin_color(rgba, geom)
    except Exception:
        values = hls[skin]
        skin_hls = (np.median(values, axis=0) if len(values)
                    else np.array([15.0, 200.0, 120.0], dtype=np.float32))

    try:
        hair_hls = target_hair_color(rgba, foreground_mask(rgba), geom)
    except Exception:
        hair_hls = None

    x0, x1 = max(0, int(fx + 0.06 * fw)), min(w, int(fx + 0.94 * fw))
    y0, y1 = max(0, int(fy + 0.14 * fh)), min(h, int(fy + 0.70 * fh))
    if x1 <= x0 or y1 <= y0:
        return "round normal", fallback
    region = np.zeros((h, w), dtype=bool)
    region[y0:y1, x0:x1] = True

    skin_hue_diff = _hue_distance(hue, skin_hls[0])
    cand = region & (rgba[:, :, 3] > 128) & (~skin)
    cand &= ~((skin_hue_diff < 12.0) & (light > float(skin_hls[1]) - 45.0))
    if hair_hls is not None:
        hair_hue_diff = _hue_distance(hue, hair_hls[0])
        hairlike = (
            (hair_hue_diff < 10.0)
            & (light > float(hair_hls[1]) - 35.0)
            & (light < float(hair_hls[1]) + 70.0)
            & (sat > float(hair_hls[2]) - 90.0)
            & (sat < float(hair_hls[2]) + 90.0)
        )
        cand &= ~hairlike
    cand &= ~((sat < 32.0) & (light > 200.0))
    cand &= light < 232.0
    cand &= (light < float(skin_hls[1]) - 35.0) | (sat > 45.0)
    eye_mask = cv2.morphologyEx(
        cand.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)
    ).astype(bool)

    count, _labels, stats, centroids = cv2.connectedComponentsWithStats(
        eye_mask.astype(np.uint8), 8
    )
    components = []
    for i in range(1, count):
        x, y, ww, hh, area = (int(stats[i, j]) for j in range(5))
        if area < 12:
            continue
        cx, cy = centroids[i]
        ncx = (cx - fx) / fw
        ncy = (cy - fy) / fh
        if not (0.10 <= ncx <= 0.90 and 0.18 <= ncy <= 0.72):
            continue
        fill = area / max(ww * hh, 1)
        aspect = ww / max(hh, 1)
        components.append((area, ww, hh, fill, aspect))
    if not components:
        return "round normal", fallback

    components.sort(key=lambda item: -item[0])
    largest = components[0][0]
    main = [c for c in components if c[0] >= max(12, 0.35 * largest)][:2]
    aspect = float(np.median([c[4] for c in main]))
    fill = float(np.median([c[3] for c in main]))
    span = float(max(c[2] for c in main) / max(fh, 1))
    pixels = float(sum(c[0] for c in main))
    metrics = {"span": span, "aspect": aspect, "fill": fill, "pixels": pixels}

    if aspect > 1.60 and fill < 0.47:
        return "closed", metrics
    shape = "square" if aspect >= 1.45 else "round"
    opening = "half" if span < 0.20 else "normal"
    return f"{shape} {opening}", metrics


def classify_expression(rgba: np.ndarray, fg: np.ndarray, geom: HeadGeometry) -> tuple[str, str]:
    fx, fy, fw, fh = geom.face
    if fw <= 0 or fh <= 0:
        return "neutral", "no-face"
    h, w = rgba.shape[:2]
    hsv = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2HSV)
    hue, sat, val = (hsv[:, :, i].astype(np.int32) for i in range(3))
    skin = skin_mask(rgba)
    yy, xx = np.indices(val.shape)
    face_pixels = skin & (yy > fy) & (yy < fy + fh) & (xx > fx) & (xx < fx + fw)
    face_v = float(np.median(val[face_pixels])) if face_pixels.any() else 235.0

    x0, x1 = max(0, int(fx + 0.22 * fw)), min(w, int(fx + 0.78 * fw))
    y0, y1 = max(0, int(fy + 0.60 * fh)), min(h, int(fy + 0.99 * fh))
    if x1 <= x0 or y1 <= y0:
        return "neutral", "no-mouth"
    sub_v, sub_s, sub_h = val[y0:y1, x0:x1], sat[y0:y1, x0:x1], hue[y0:y1, x0:x1]
    dark = sub_v < face_v - 28
    red = ((sub_h < 12) | (sub_h > 165)) & (sub_s > 60) & (sub_v < 245)
    mask = (dark | red) & (rgba[y0:y1, x0:x1, 3] > 128)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), 8
    )

    components = []
    roi_h, roi_w = mask.shape
    for i in range(1, count):
        x, y, ww, hh, area = (int(stats[i, j]) for j in range(5))
        if area < 3:
            continue
        if x <= 0 or y <= 0 or x + ww >= roi_w or y + hh >= roi_h:
            continue
        gx, gy = x0 + x, y0 + y
        cx = (gx + ww / 2.0 - fx) / fw
        cy = (gy + hh / 2.0 - fy) / fh
        if not (0.28 <= cx <= 0.72 and 0.64 <= cy <= 0.97):
            continue
        if hh > 0.25 * fh or ww / max(hh, 1) < 0.7:
            continue
        components.append({
            "label": i, "area": area, "x": gx, "y": gy,
            "w": ww, "h": hh, "cx": cx, "cy": cy,
            "fill": area / max(ww * hh, 1),
            "aspect": ww / max(hh, 1),
        })
    if not components:
        return "neutral", "no-mouth"

    open_candidates = [
        c for c in components
        if (c["area"] > 0.008 * fw * fh and c["w"] > 0.10 * fw
            and 0.36 <= c["cx"] <= 0.64
            and 1.0 <= c["aspect"] <= 4.0 and c["fill"] > 0.45)
    ]
    if open_candidates:
        best = max(open_candidates, key=lambda c: c["area"])
        return "happy", f"open mouth (fill {best['fill']:.2f})"

    components.sort(key=lambda c: -c["area"])
    anchor = components[0]
    group = [
        c for c in components
        if abs(c["cy"] - anchor["cy"]) <= 0.05
        and abs(c["cx"] - anchor["cx"]) <= 0.30
    ]
    union = np.isin(labels, [c["label"] for c in group])
    ys, xs = np.nonzero(union)
    if len(xs) < 5:
        return "neutral", "tiny"
    cols: dict[int, list[int]] = {}
    for x, y in zip(xs, ys):
        cols.setdefault(int(x), []).append(int(y))
    columns = sorted(cols)
    if len(columns) < 4:
        return "neutral", "tiny"
    n_edge = max(1, len(columns) // 5)
    left = float(np.median(np.concatenate([cols[x] for x in columns[:n_edge]])))
    right = float(np.median(np.concatenate([cols[x] for x in columns[-n_edge:]])))
    mid_cols = columns[len(columns) // 3: 2 * len(columns) // 3 + 1]
    mid = float(np.median(np.concatenate([cols[x] for x in mid_cols])))
    curve = (left + right) / 2.0 - mid
    smile_limit = max(0.8, 0.006 * fh)
    sad_limit = max(1.0, 0.010 * fh)
    if curve <= -smile_limit:
        return "smile", f"curve {curve:.1f}"
    if curve >= sad_limit:
        return "sad", f"curve {curve:.1f}"
    return "neutral", f"flat curve {curve:.1f}"


def target_hair_color(rgba: np.ndarray, fg: np.ndarray, geom: HeadGeometry) -> np.ndarray:
    hair = _hair_pixels(rgba, fg, geom)
    hls = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2HLS)
    mask = hair & (hls[:, :, 2] > 60) & (hls[:, :, 1] > 25) & (hls[:, :, 1] < 235)
    values = hls[mask]
    if len(values) < 32:
        values = hls[hair]
    if len(values) == 0:
        return np.array([90.0, 120.0, 120.0], dtype=np.float32)
    return np.median(values, axis=0)


def target_skin_color(rgba: np.ndarray, geom: HeadGeometry) -> np.ndarray:
    fx, fy, fw, fh = geom.face
    h, w = rgba.shape[:2]
    hls = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2HLS)
    skin = skin_mask(rgba)
    yy, xx = np.indices((h, w))
    mask = skin & (yy >= fy) & (yy < fy + fh) & (xx >= fx) & (xx < fx + fw)
    mask &= (hls[:, :, 0] <= 28) & (hls[:, :, 1] >= 120) & (hls[:, :, 1] <= 253)
    mask &= (hls[:, :, 2] >= 20) & (hls[:, :, 2] <= 180)
    values = hls[mask]
    if len(values) < 32:
        loose = (skin & (yy >= fy) & (yy < fy + fh) & (xx >= fx) & (xx < fx + fw)
                 & (hls[:, :, 1] >= 60) & (hls[:, :, 2] >= 12))
        values = hls[loose]
    if len(values) < 32:
        roi = (skin_mask(rgba) & (yy >= fy) & (yy < fy + fh)
               & (xx >= fx) & (xx < fx + fw))
        values = hls[roi]
    if len(values) == 0:
        values = hls[skin]
    if len(values) == 0:
        return np.array([18.0, 210.0, 110.0], dtype=np.float32)
    return np.median(values, axis=0)


def _colored_hair_mask(rgba: np.ndarray, hls: np.ndarray) -> np.ndarray:
    return (
        (rgba[:, :, 3] > 32)
        & (hls[:, :, 2] > MIN_SAT)
        & (hls[:, :, 1] > MIN_LIGHT)
        & (hls[:, :, 1] < MAX_LIGHT)
    )


def hair_median(layers: tuple[Image.Image, ...]) -> np.ndarray:
    values = []
    for layer in layers:
        rgba = np.asarray(layer.convert("RGBA"))
        hls = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2HLS)
        values.append(hls[_colored_hair_mask(rgba, hls)])
    merged = np.concatenate(values)
    if len(merged) == 0:
        raise ValueError("No colored hair pixels found in the hair layers")
    return np.median(merged, axis=0)


def recolor_hair(layer: Image.Image, target_hls: np.ndarray, source_hls: np.ndarray) -> Image.Image:
    rgba = np.asarray(layer.convert("RGBA")).copy()
    hls = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2HLS).astype(np.float32)
    colored = _colored_hair_mask(rgba, hls)
    if not np.any(colored):
        return layer.convert("RGBA")
    hue_delta = (float(target_hls[0]) - float(source_hls[0]) + 90.0) % 180.0 - 90.0
    light_ratio = clamp(float(target_hls[1]) / max(float(source_hls[1]), 1.0), 0.6, 1.6)
    sat_ratio = clamp(float(target_hls[2]) / max(float(source_hls[2]), 1.0), 0.6, 1.6)
    hls[colored, 0] = (hls[colored, 0] + hue_delta) % 180.0
    hls[colored, 1] = np.clip(hls[colored, 1] * light_ratio, 0, 255)
    hls[colored, 2] = np.clip(hls[colored, 2] * sat_ratio, 0, 255)
    rgba[:, :, :3] = cv2.cvtColor(np.round(hls).astype(np.uint8), cv2.COLOR_HLS2RGB)
    return Image.fromarray(rgba, "RGBA")


def _hue_distance(hue: np.ndarray, reference: float) -> np.ndarray:
    diff = np.abs(hue - float(reference))
    return np.minimum(diff, 180.0 - diff)


def target_eye_color(rgba: np.ndarray, fg: np.ndarray, geom: HeadGeometry,
                     skin_hls: np.ndarray, hair_hls: np.ndarray) -> np.ndarray | None:
    fx, fy, fw, fh = geom.face
    h, w = rgba.shape[:2]
    hls = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2HLS).astype(np.float32)
    hue, light, sat = hls[:, :, 0], hls[:, :, 1], hls[:, :, 2]
    x0, x1 = max(0, int(fx + 0.08 * fw)), min(w, int(fx + 0.92 * fw))
    y0, y1 = max(0, int(fy + 0.18 * fh)), min(h, int(fy + 0.68 * fh))
    if x1 <= x0 or y1 <= y0:
        return None
    region = np.zeros((h, w), dtype=bool)
    region[y0:y1, x0:x1] = True

    cand = (
        region & (rgba[:, :, 3] > 128) & (light >= 32) & (light <= 232)
        & (sat > 25) & ~((sat < 30) & (light > 205))
    )
    skin_hue_diff = _hue_distance(hue, skin_hls[0])
    cand &= ~((skin_hue_diff < 10.0) & (light > float(skin_hls[1]) - 60.0))
    hair_hue_diff = _hue_distance(hue, hair_hls[0])
    hairlike = (
        (hair_hue_diff < 10.0)
        & (light > float(hair_hls[1]) - 35.0)
        & (light < float(hair_hls[1]) + 70.0)
        & (sat > float(hair_hls[2]) - 90.0)
        & (sat < float(hair_hls[2]) + 90.0)
    )
    cand &= ~hairlike

    cool = cand & (skin_hue_diff > 22.0) & (sat >= 30.0)
    warm = (
        cand & (skin_hue_diff <= 22.0)
        & (light < float(skin_hls[1]) - 40.0)
        & (sat >= 35.0)
    )
    if int(cool.sum()) > int(warm.sum()) and int(cool.sum()) >= 16:
        values = hls[cool]
    elif int(warm.sum()) >= 16:
        values = hls[warm]
    else:
        return None
    return np.median(values, axis=0)


def recolor_eyes(layer: Image.Image, target_hls: np.ndarray) -> Image.Image:
    rgba = np.asarray(layer.convert("RGBA")).copy()
    hls = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2HLS).astype(np.float32)
    colored = _colored_hair_mask(rgba, hls)
    if int(colored.sum()) < 32:
        return layer.convert("RGBA")
    source_hls = np.median(hls[colored], axis=0)
    hue_delta = (float(target_hls[0]) - float(source_hls[0]) + 90.0) % 180.0 - 90.0
    light_ratio = clamp(float(target_hls[1]) / max(float(source_hls[1]), 1.0), 0.6, 1.6)
    sat_ratio = clamp(float(target_hls[2]) / max(float(source_hls[2]), 1.0), 0.6, 1.6)
    hls[colored, 0] = (hls[colored, 0] + hue_delta) % 180.0
    hls[colored, 1] = np.clip(hls[colored, 1] * light_ratio, 0, 255)
    hls[colored, 2] = np.clip(hls[colored, 2] * sat_ratio, 0, 255)
    rgba[:, :, :3] = cv2.cvtColor(np.round(hls).astype(np.uint8), cv2.COLOR_HLS2RGB)
    return Image.fromarray(rgba, "RGBA")


def recolor_face(layer: Image.Image, target_hls: np.ndarray) -> Image.Image:
    rgba = np.asarray(layer.convert("RGBA")).copy()
    hls = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2HLS).astype(np.float32)
    alpha = rgba[:, :, 3]
    skin = (alpha > 32) & (hls[:, :, 0] <= 28)
    skin &= (hls[:, :, 1] >= 100) & (hls[:, :, 2] >= 20) & (hls[:, :, 2] <= 220)
    if not np.any(skin):
        return layer.convert("RGBA")
    source_hls = np.median(hls[skin], axis=0)
    hue_delta = (float(target_hls[0]) - float(source_hls[0]) + 90.0) % 180.0 - 90.0
    light_ratio = clamp(float(target_hls[1]) / max(float(source_hls[1]), 1.0), 0.8, 1.2)
    sat_ratio = clamp(float(target_hls[2]) / max(float(source_hls[2]), 1.0), 0.7, 1.35)
    hls[skin, 0] = (hls[skin, 0] + hue_delta) % 180.0
    hls[skin, 1] = np.clip(hls[skin, 1] * light_ratio, 0, 255)
    hls[skin, 2] = np.clip(hls[skin, 2] * sat_ratio, 0, 255)
    rgba[:, :, :3] = cv2.cvtColor(np.round(hls).astype(np.uint8), cv2.COLOR_HLS2RGB)
    return Image.fromarray(rgba, "RGBA")


@lru_cache(maxsize=None)
def moe_subspace(view: str, k: int = 24) -> MoeSubspace:
    samples = []
    folder = ASSETS / view
    for hair in HAIR_OPTIONS:
        if not _has_hair(folder, hair):
            continue
        for eyes in EYE_OPTIONS:
            for bangs in (True, False):
                for expression in EXPRESSION_OPTIONS:
                    layers = [layer for _, layer in assemble_kit(view, hair, eyes, bangs, expression)]
                    rgba = np.asarray(composite_layers(layers))
                    gray = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
                    samples.append(gray)
    return MoeSubspace.fit(samples, k=k)


def grayscale_canonical(rgba: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0


@dataclass
class Recognition:
    geometry: HeadGeometry
    hair: str
    hair_score: float
    eyes: str
    eye_scores: dict[str, float]
    bangs: bool
    bangs_score: float
    expression: str
    expression_note: str


def recognise(rgba: np.ndarray, override: dict | None = None) -> Recognition:
    geom = locate_head(rgba)
    if override:
        apply_geometry_override(geom, override)
    fg = foreground_mask(rgba)
    hair, hair_score = classify_hair(rgba, fg, geom)
    eyes, eye_scores = classify_eyes(rgba, geom)
    bangs, bangs_score = classify_bangs(rgba, fg, geom)
    expression, note = classify_expression(rgba, fg, geom)
    rec = Recognition(geom, hair, hair_score, eyes, eye_scores, bangs, bangs_score, expression, note)
    if override:
        apply_trait_override(rec, override)
    return rec


def render_head(source: Image.Image, rec: Recognition,
                alpha: float = 1.0) -> tuple[Image.Image, np.ndarray]:
    rgba_src = np.asarray(source.convert("RGBA"))
    fg = foreground_mask(rgba_src)
    geom = rec.geometry

    layers = assemble_kit(geom.view, rec.hair, rec.eyes, rec.bangs, rec.expression)
    anchor, kit_width = kit_anchor_and_width(layers, geom.view)
    scale = clamp(target_head_width(geom) / max(kit_width, 1.0), 0.15, 4.0)
    dst_x = geom.center_x
    if geom.view == "3per4":
        kit_cx = kit_silhouette_center(layers, geom.view)
        if geom.direction != KIT_3PER4_DIRECTION:
            kit_cx = CANVAS[0] - kit_cx
        anchor = (kit_cx, anchor[1])
        dst_x = target_silhouette_center(fg, geom)
    matrix = similarity_matrix(anchor, (dst_x + geom.shift_x, geom.top), scale)

    structure_rgb = np.asarray(composite_layers([layer for _, layer in layers]))
    moe_gray = grayscale_canonical(structure_rgb)

    inv_matrix = cv2.invertAffineTransform(matrix)
    target_aligned_pil = warp_rgba(source, inv_matrix, CANVAS)
    target_aligned = np.asarray(target_aligned_pil)
    target_gray = grayscale_canonical(target_aligned)

    subspace = moe_subspace(geom.view, 24)
    recon_gray = subspace.replace(target_gray, moe_gray, alpha).reshape(CANVAS[1], CANVAS[0])
    delta = recon_gray - moe_gray

    target_hair = target_hair_color(rgba_src, fg, geom)
    target_skin = target_skin_color(rgba_src, geom)
    target_eye = (target_eye_color(rgba_src, fg, geom, target_skin, target_hair)
                  if rec.eyes != "closed" else None)

    by_name = dict(layers)
    hair_names = ("back", "side_hair", "bangs", "no_bangs")
    source_hair = hair_median(tuple(
        by_name[name] for name in hair_names if name in by_name
    ))
    recolored: list[Image.Image] = []
    for name, layer in layers:
        if name in hair_names:
            recolored.append(recolor_hair(layer, target_hair, source_hair))
        elif name == "face":
            recolored.append(recolor_face(layer, target_skin))
        elif name == "eyes" and target_eye is not None:
            recolored.append(recolor_eyes(layer, target_eye))
        else:
            recolored.append(layer)

    colored_rgba = np.asarray(composite_layers(recolored)).astype(np.float32) / 255.0
    rgb = colored_rgba[:, :, :3] + (delta * (colored_rgba[:, :, 3] > 0))[..., None]
    colored_rgba[:, :, :3] = np.clip(rgb, 0.0, 1.0)
    canonical = Image.fromarray(
        np.clip(colored_rgba * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGBA"
    )
    neck_fade = np.asarray(canonical).copy()
    neck_fade[:, :, 3] = np.round(
        neck_fade[:, :, 3].astype(np.float32) * _neck_fade_mask(geom.view)
    ).astype(np.uint8)
    canonical = Image.fromarray(neck_fade, "RGBA")
    if geom.view == "3per4" and geom.direction != KIT_3PER4_DIRECTION:
        canonical = canonical.transpose(Image.FLIP_LEFT_RIGHT)
    return canonical, matrix


def _chin_in_canonical(view: str) -> float:
    head = load_asset(ASSETS / view, "head.png")
    alpha = np.asarray(head.getchannel("A"))
    widths = (alpha > 32).sum(axis=1)
    rows = np.nonzero(widths)[0]
    bottom = int(rows.max())
    neck_width = int(np.median(widths[max(int(rows.min()), bottom - 6):bottom + 1]))
    chin = bottom
    for y in range(bottom, int(rows.min()), -1):
        if widths[y] > neck_width + 6:
            chin = y
            break
    on_base = head.width <= BASE_CANVAS[0] and head.height <= BASE_CANVAS[1]
    offset = (DOC_BASE_OFFSET[1] + DOC_PAD[1]) if on_base else DOC_PAD[1]
    return float(chin + offset)


def _neck_fade_mask(view: str, hold: float = 0.35) -> np.ndarray:
    head = to_canvas(load_asset(ASSETS / view, "head.png"))
    alpha = np.asarray(head.getchannel("A"))
    chin = _chin_in_canonical(view)
    top = int(np.ceil(chin))
    rows = np.nonzero((alpha > 8).any(axis=1))[0]
    rows = rows[rows >= top]
    fade = np.ones(alpha.shape, dtype=np.float32)
    if rows.size == 0:
        return fade
    bottom = int(rows.max())
    height = max(bottom - top + 1, 1)
    start = min(bottom, top + max(1, int(round(height * hold))))
    ramp = np.clip(
        (bottom - np.arange(alpha.shape[0], dtype=np.float32)) / max(bottom - start, 1),
        0.0, 1.0,
    )
    yy = np.arange(alpha.shape[0])[:, None]
    neck = (alpha > 8) & (yy >= top)
    fade[neck] = np.broadcast_to(ramp[:, None], alpha.shape)[neck]
    return fade


def old_head_mask(rgba: np.ndarray, geom: HeadGeometry) -> np.ndarray:
    fx, fy, fw, fh = geom.face
    h, w = rgba.shape[:2]
    yy, xx = np.indices((h, w))
    cx = fx + fw / 2.0
    fg = foreground_mask(rgba)
    window = fg & (yy <= geom.chin_y + 2)
    face = ((xx - cx) / max(0.7 * fw, 1)) ** 2 + ((yy - (fy + 0.45 * fh)) / max(0.75 * fh, 1)) ** 2 <= 1

    count, labels, stats, cents = cv2.connectedComponentsWithStats(
        skin_mask(rgba).astype(np.uint8), 8)
    limbs = [i for i in range(1, count)
             if stats[i, cv2.CC_STAT_AREA] >= 0.03 * fw * fh
             and abs(cents[i][0] - cx) > 0.8 * fw]
    protect = cv2.dilate(np.isin(labels, limbs).astype(np.uint8),
                         np.ones((5, 5), np.uint8)).astype(bool) & ~face

    hls = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2HLS).astype(np.float32)
    hair_hls = target_hair_color(rgba, fg, geom)
    hairlike = ((_hue_distance(hls[:, :, 0], hair_hls[0]) < 14.0)
                & (np.abs(hls[:, :, 1] - float(hair_hls[1])) < 80.0)
                & (hls[:, :, 2] > 30))
    seed = window & face
    _, parts = cv2.connectedComponents((seed | (window & hairlike & ~protect)).astype(np.uint8), 8)
    attached = np.isin(parts, np.unique(parts[seed])) & (parts > 0)
    crown_half = max(1.15 * fw, 0.65 * geom.target_width)
    crown = window & (yy < fy + 0.15 * fh) & (np.abs(xx - cx) <= crown_half)

    erase = (attached | crown | (window & hairlike)) & ~protect
    erase = cv2.dilate(erase.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    return erase & ~protect & (yy <= geom.chin_y + 2)


def render_context(source: Image.Image, head_canonical: Image.Image, rec: Recognition,
                   matrix: np.ndarray) -> Image.Image:
    padded_top = 80
    padded = Image.new("RGBA", (source.width, source.height + padded_top), (0, 0, 0, 0))
    padded.alpha_composite(source.convert("RGBA"), dest=(0, padded_top))
    arr = np.asarray(padded).copy()
    geom = rec.geometry
    chin = geom.chin_y + padded_top
    old = old_head_mask(np.asarray(source.convert("RGBA")), geom)
    mask = np.zeros(arr.shape[:2], dtype=np.uint8)
    mask[padded_top:] = old.astype(np.uint8) * 255
    yy = np.indices(arr.shape[:2])[0]
    mask = cv2.GaussianBlur(mask, (0, 0), 1.5)
    keep = 1.0 - mask.astype(np.float32) / 255.0
    arr[:, :, 3] = np.clip(arr[:, :, 3].astype(np.float32) * keep + 0.5, 0, 255).astype(np.uint8)
    near = cv2.dilate(mask, np.ones((9, 9), np.uint8)) > 0
    count, parts, stats, _ = cv2.connectedComponentsWithStats(
        (arr[:, :, 3] > 0).astype(np.uint8), 8)
    for i in range(1, count):
        if stats[i, cv2.CC_STAT_AREA] < 400 and near[parts == i].any():
            arr[:, :, 3][parts == i] = 0
    result = Image.fromarray(arr, "RGBA")

    head_for_stitch = head_canonical
    alpha = np.asarray(head_canonical.getchannel("A"))
    rows = np.nonzero((alpha > 20).any(axis=1))[0]
    chin_canonical = _chin_in_canonical(geom.view)
    if rows.size and rows.max() - chin_canonical > 60:
        bottom, fade = int(rows.max()), 32
        ramp = np.clip((bottom - np.arange(alpha.shape[0], dtype=np.float32)) / fade, 0.0, 1.0)
        rgba = np.asarray(head_canonical).copy()
        rgba[:, :, 3] = np.round(rgba[:, :, 3] * ramp[:, None]).astype(np.uint8)
        head_for_stitch = Image.fromarray(rgba, "RGBA")

    stitch = matrix.copy()
    current_chin = stitch[1, 1] * chin_canonical + stitch[1, 2]
    stitch[1, 2] += geom.chin_y - current_chin
    stitch[1, 2] += padded_top

    head_alpha = np.asarray(head_for_stitch.getchannel("A"))
    hys, hxs = np.nonzero(head_alpha > 0)
    left = top = 0
    right, bottom = result.size
    if len(hxs):
        corners = np.array([
            [hxs.min(), hys.min()], [hxs.max() + 1, hys.min()],
            [hxs.max() + 1, hys.max() + 1], [hxs.min(), hys.max() + 1],
        ], dtype=np.float64)
        moved = corners @ stitch[:, :2].astype(np.float64).T + stitch[:, 2].astype(np.float64)
        hx0, hy0 = np.floor(moved.min(axis=0)).astype(int)
        hx1, hy1 = np.ceil(moved.max(axis=0)).astype(int)
        if hx0 < 0 or hy0 < 0 or hx1 > right or hy1 > bottom:
            margin = 8
            left, top = min(0, hx0 - margin), min(0, hy0 - margin)
            right, bottom = max(right, hx1 + margin), max(bottom, hy1 + margin)

    canvas = Image.new("RGBA", (right - left, bottom - top), (0, 0, 0, 0))
    if left or top:
        canvas.alpha_composite(result, dest=(-left, -top))
    else:
        canvas.paste(result, (0, 0))
    shifted = stitch.copy()
    shifted[0, 2] -= left
    shifted[1, 2] -= top
    head_on = warp_rgba(head_for_stitch, shifted, canvas.size)
    canvas.alpha_composite(head_on)
    return canvas


def load_overrides() -> dict[str, dict]:
    if not OVERRIDES_FILE.exists():
        return {}
    try:
        data = json.loads(OVERRIDES_FILE.read_text())
    except (json.JSONDecodeError, OSError):
        return {}
    return data if isinstance(data, dict) else {}


_TRAIT_KEYS = {
    "view": "view", "hair": "hair", "eyes": "eyes",
    "bangs": "bangs", "expression": "expression",
}
_GEOM_KEYS = ("top", "center_x", "chin_y", "width", "shoulder_width", "face", "direction",
              "target_width", "shift_x")

_KNOWN_OVERRIDE_KEYS = {
    "view", "hair", "eyes", "bangs", "expression", "geom",
    "remove_color", "remove_tol", "geom_from",
}


def _validate_override(path: Path, override: dict) -> None:
    for key in override:
        if key not in _KNOWN_OVERRIDE_KEYS:
            print(f"warning: {path.name}: unknown override key {key!r} (ignored)",
                  file=sys.stderr)
    geom = override.get("geom", {})
    for key in geom:
        if key not in _GEOM_KEYS:
            print(f"warning: {path.name}: unknown geom key {key!r} (ignored)",
                  file=sys.stderr)
    if "target_width" in geom and float(geom["target_width"]) <= 0:
        print(f"warning: {path.name}: geom.target_width must be > 0 "
              f"(got {geom['target_width']}); using the automatic head size",
              file=sys.stderr)


def apply_geometry_override(geom: HeadGeometry, override: dict) -> None:
    geom_override = override.get("geom", {})
    for key in _GEOM_KEYS:
        if key not in geom_override:
            continue
        value = geom_override[key]
        if key == "face":
            value = tuple(int(v) for v in value)
            geom.face = value
            geom.center_x = value[0] + value[2] / 2.0
            geom.chin_y = float(value[1] + value[3])
            continue
        setattr(geom, key, value)
    if "center_x" in geom_override:
        geom.center_x = float(geom_override["center_x"])
    if "chin_y" in geom_override:
        geom.chin_y = float(geom_override["chin_y"])


def apply_trait_override(rec: Recognition, override: dict) -> None:
    geom = rec.geometry
    for src, attr in _TRAIT_KEYS.items():
        if src not in override:
            continue
        value = override[src]
        if attr == "view":
            geom.view = value
        elif attr == "hair":
            rec.hair = value
        elif attr == "eyes":
            rec.eyes = value
        elif attr == "bangs":
            rec.bangs = bool(value)
        elif attr == "expression":
            rec.expression = normalise_expression(value)


def apply_override(rec: Recognition, override: dict) -> None:
    apply_geometry_override(rec.geometry, override)
    apply_trait_override(rec, override)


def strip_color(source: Image.Image, color, tol: float = 60.0,
                feather: float = 12.0) -> Image.Image:
    rgba = np.asarray(source.convert("RGBA")).astype(np.int32).copy()
    target = np.asarray(color, dtype=np.int32)
    diff = rgba[:, :, :3] - target
    dist = np.sqrt((diff.astype(np.float64) ** 2).sum(axis=2))
    keep = np.clip((dist - tol) / max(feather, 1e-6), 0.0, 1.0)
    rgba[:, :, 3] = np.clip(rgba[:, :, 3].astype(np.float64) * keep, 0, 255).astype(np.int32)
    return Image.fromarray(rgba.astype(np.uint8), "RGBA")


def override_for(path: Path, overrides: dict[str, dict]) -> dict:
    keys = [k for k in overrides
            if any(c in k for c in "*?[") and fnmatch.fnmatch(path.name, k)]
    keys += [k for k in (path.stem, path.name) if k in overrides]
    merged: dict = {}
    for key in keys:
        entry = overrides[key]
        geom = {**merged.get("geom", {}), **entry.get("geom", {})}
        merged.update(entry)
        if geom:
            merged["geom"] = geom
    stray = {k: merged.pop(k) for k in list(merged) if k in _GEOM_KEYS}
    if stray:
        merged["geom"] = {**merged.get("geom", {}), **stray}
    _validate_override(path, merged)
    return merged


def borrow_geometry(path: Path, override: dict, overrides: dict[str, dict]) -> dict:
    name = override.get("geom_from")
    if not name or name == path.name:
        return override
    ref_path = path.with_name(name)
    if not ref_path.exists():
        raise FileNotFoundError(f"{path.name}: geom_from file not found: {ref_path}")
    ref_override = override_for(ref_path, overrides)
    source = prepare_source(ref_path)
    if ref_override.get("remove_color") is not None:
        source = strip_color(source, ref_override["remove_color"],
                             float(ref_override.get("remove_tol", 60.0)))
    geom = locate_head(np.asarray(source))
    apply_geometry_override(geom, ref_override)
    borrowed = {key: getattr(geom, key) for key in _GEOM_KEYS if key != "target_width"}
    return {**override, "geom": {**borrowed, **override.get("geom", {})}}


def process_target(path: Path, output_dir: Path,
                   overrides: dict[str, dict] | None = None) -> tuple[Recognition, Path]:
    source = prepare_source(path)
    override = borrow_geometry(path, override_for(path, overrides or {}), overrides or {})
    if override and override.get("remove_color") is not None:
        source = strip_color(source, override["remove_color"],
                             float(override.get("remove_tol", 60.0)))
    rgba = np.asarray(source)
    rec = recognise(rgba, override=override)

    canonical, matrix = render_head(source, rec, alpha=1.0)
    context = render_context(source, canonical, rec, matrix)
    context_path = output_dir / f"{path.stem}.png"
    context.save(context_path)
    return rec, context_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Replace a sprite's head with a moe head kit.")
    parser.add_argument("--context", action="store_true",
                        help="write the head stitched onto the original body (the default)")
    parser.parse_args()
    OUTPUTS.mkdir(parents=True, exist_ok=True)

    images = sorted(
        p for p in TARGETS.iterdir()
        if p.suffix.lower() in {".png", ".webp"} and not p.name.lower().startswith("reference_")
    )

    overrides = load_overrides()
    for path in images:
        rec, context_path = process_target(path, OUTPUTS, overrides)
        eye_bits = ", ".join(f"{k}={v:.2f}" for k, v in rec.eye_scores.items()) or "n/a"
        written_bits = (str(context_path.relative_to(ROOT))
                        if context_path.is_relative_to(ROOT) else str(context_path))
        print(
            f"{path.name}: view={rec.geometry.view} hair={rec.hair} (ratio {rec.hair_score:.2f}) "
            f"eyes={rec.eyes} [{eye_bits}] bangs={rec.bangs} ({rec.bangs_score:.2f}) "
            f"expression={rec.expression} ({rec.expression_note}) "
            f"head@({rec.geometry.center_x:.0f},{rec.geometry.top:.0f}) w={rec.geometry.width:.0f} "
            f"shoulders={rec.geometry.shoulder_width:.0f} target_w={target_head_width(rec.geometry):.0f} "
            f"-> {written_bits}"
        )


if __name__ == "__main__":
    main()
