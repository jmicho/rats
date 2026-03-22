#!/usr/bin/env python3
"""
Analyze videos in a directory using metadata from analysis.json.

Per-frame pipeline:
  0) (Optional) Inpaint using a bitmap mask (remove overlays like timestamps)
  1) Fill INNER ellipse area with white (on GRAYSCALE).
  2) Fill everything OUTSIDE the OUTER ellipse with white (on GRAYSCALE).
  3) Horizontally scale working image by x_scale (from metadata) BEFORE thresholding.
  4) Threshold at L = <threshold from metadata> (<= L -> 0, > L -> 255).
  5) Fill mask rectangles with white on the BINARY image (rect X & W are scaled by x_scale).
  6) Morphological opening (erode + dilate) with 2 iterations.
  7) Find the largest 8-connected component among BLACK pixels; compute its area & centroid (scaled),
     then map centroid X back to original coords.
  8) Low-pass filter the area (2nd-order Butterworth, online).
  9) Classification + overlay:
       - filtered_area >= area_threshold -> "IN" (green), inside_ring = 1
       - else -> "OUT" (red),  inside_ring = 0
     Overlay draws:
       - Inner/outer ellipse + mask outlines (always)
       - Centroid cross ONLY IF label == "IN"
       - Frame number in the bottom-left corner (next to the label)
 10) Write CSV row and output frame into <basename>_analyzed<ext> video.

CSV columns: time_s, num_pixels, center_x, center_y, filtered_area, inside_ring
Input videos whose basename ends with "_analyzed" are ignored.

analysis.json fields:
  - inner_ellipse, outer_ellipse, masks (rects)
  - threshold (grayscale threshold)
  - area_threshold (compare against filtered area)
  - filter: { order: 2, cutoff_hz: <float> }   # order fixed to 2 internally
  - x_scale: <float> (horizontal scale applied before threshold; default 1.0)
"""

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm


# ----------------------------- Metadata -----------------------------


def load_metadata(meta_path: Path) -> Dict:
    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)

    def _rect_from(d: Dict) -> Tuple[int, int, int, int]:
        return int(d["x"]), int(d["y"]), int(d["w"]), int(d["h"])

    try:
        inner = _rect_from(meta["inner_ellipse"])
        outer = _rect_from(meta["outer_ellipse"])
        masks = [_rect_from(m) for m in meta.get("masks", [])]
    except KeyError as e:
        raise KeyError(f"Missing key in analysis.json: {e}") from e
    except (TypeError, ValueError) as e:
        raise ValueError(f"Bad value in analysis.json: {e}") from e

    # Grayscale threshold
    try:
        threshold = int(meta.get("threshold", 161))
    except (TypeError, ValueError):
        threshold = 161

    # Area threshold for IN/OUT
    try:
        area_threshold = float(meta.get("area_threshold", 0))
    except (TypeError, ValueError):
        area_threshold = 0.0

    # Filter params (order fixed to 2)
    filt = meta.get("filter", {}) or {}
    filt_order = int(filt.get("order", 2))
    filt_cutoff_hz = float(filt.get("cutoff_hz", 2.0))

    # x scaling factor
    try:
        x_scale = float(meta.get("x_scale", 1.0))
        if x_scale <= 0:
            x_scale = 1.0
    except (TypeError, ValueError):
        x_scale = 1.0

    return {
        "inner_ellipse": inner,
        "outer_ellipse": outer,
        "masks": masks,
        "threshold": threshold,
        "area_threshold": area_threshold,
        "filter": {"order": filt_order, "cutoff_hz": filt_cutoff_hz},
        "x_scale": x_scale,
    }


# --------------------------- Geometry & drawing ----------------------


def _rect_to_ellipse_params(
    rect: Tuple[int, int, int, int],
) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    x, y, w, h = rect
    cx = int(round(x + w / 2.0))
    cy = int(round(y + h / 2.0))
    ax = max(0, int(round(w / 2.0)))
    ay = max(0, int(round(h / 2.0)))
    return (cx, cy), (ax, ay)


def _fill_inner_ellipse_white(
    img_gray: np.ndarray, rect: Tuple[int, int, int, int]
) -> None:
    center, axes = _rect_to_ellipse_params(rect)
    if axes[0] > 0 and axes[1] > 0:
        cv2.ellipse(
            img_gray,
            center,
            axes,
            0,
            0,
            360,
            255,
            thickness=cv2.FILLED,
            lineType=cv2.LINE_8,
        )


def _fill_outside_outer_ellipse_white(
    img_gray: np.ndarray, rect: Tuple[int, int, int, int]
) -> None:
    h, w = img_gray.shape[:2]
    center, axes = _rect_to_ellipse_params(rect)
    if axes[0] <= 0 or axes[1] <= 0:
        return
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(
        mask, center, axes, 0, 0, 360, 255, thickness=cv2.FILLED, lineType=cv2.LINE_8
    )
    img_gray[mask == 0] = 255


def _fill_rect_white(img: np.ndarray, rect: Tuple[int, int, int, int]) -> None:
    x, y, w, h = rect
    H, W = img.shape[:2]
    x = max(0, x)
    y = max(0, y)
    w = max(0, min(w, W - x))
    h = max(0, min(h, H - y))
    if w > 0 and h > 0:
        cv2.rectangle(
            img, (x, y), (x + w, y + h), 255, thickness=cv2.FILLED, lineType=cv2.LINE_8
        )


def _draw_outlines(
    frame_bgr: np.ndarray,
    inner_rect: Tuple[int, int, int, int],
    outer_rect: Tuple[int, int, int, int],
    masks: List[Tuple[int, int, int, int]],
) -> None:
    inner_center, inner_axes = _rect_to_ellipse_params(inner_rect)
    outer_center, outer_axes = _rect_to_ellipse_params(outer_rect)
    if inner_axes[0] > 0 and inner_axes[1] > 0:
        cv2.ellipse(
            frame_bgr,
            inner_center,
            inner_axes,
            0,
            0,
            360,
            (255, 255, 255),
            2,
            cv2.LINE_8,
        )
    if outer_axes[0] > 0 and outer_axes[1] > 0:
        cv2.ellipse(
            frame_bgr,
            outer_center,
            outer_axes,
            0,
            0,
            360,
            (255, 255, 255),
            2,
            cv2.LINE_8,
        )
    H, W = frame_bgr.shape[:2]
    for r in masks:
        x, y, w, h = r
        x = max(0, x)
        y = max(0, y)
        w = max(0, min(w, W - x))
        h = max(0, min(h, H - y))
        if w > 0 and h > 0:
            cv2.rectangle(
                frame_bgr, (x, y), (x + w, y + h), (255, 255, 255), 2, cv2.LINE_8
            )


def _draw_centroid_cross(
    frame_bgr: np.ndarray, cx: float, cy: float, size: int = 12, thickness: int = 2
) -> None:
    if not (np.isfinite(cx) and np.isfinite(cy)):
        return
    x = int(round(cx))
    y = int(round(cy))
    H, W = frame_bgr.shape[:2]
    if x < 0 or y < 0 or x >= W or y >= H:
        return
    color = (255, 255, 255)
    cv2.line(
        frame_bgr,
        (max(0, x - size), y),
        (min(W - 1, x + size), y),
        color,
        thickness,
        cv2.LINE_AA,
    )
    cv2.line(
        frame_bgr,
        (x, max(0, y - size)),
        (x, min(H - 1, y + size)),
        color,
        thickness,
        cv2.LINE_AA,
    )


# -------------------- Butterworth (biquad) filter --------------------


def biquad_lowpass_butterworth_2nd(fs: float, fc: float):
    if fc <= 0:
        fc = 1e-6
    nyq = max(1e-6, fs / 2.0)
    fc = min(fc, 0.99 * nyq)

    omega = 2.0 * np.pi * (fc / fs)
    sn = np.sin(omega)
    cs = np.cos(omega)
    Q = 1.0 / np.sqrt(2.0)
    alpha = sn / (2.0 * Q)

    b0 = (1 - cs) / 2.0
    b1 = 1 - cs
    b2 = (1 - cs) / 2.0
    a0 = 1 + alpha
    a1 = -2 * cs
    a2 = 1 - alpha
    return b0, b1, b2, a0, a1, a2


class BiquadFilter:
    def __init__(self, fs: float, fc: float):
        b0, b1, b2, a0, a1, a2 = biquad_lowpass_butterworth_2nd(fs, fc)
        self.b0 = b0 / a0
        self.b1 = b1 / a0
        self.b2 = b2 / a0
        self.a1 = a1 / a0
        self.a2 = a2 / a0
        self.x1 = 0.0
        self.x2 = 0.0
        self.y1 = 0.0
        self.y2 = 0.0

    def step(self, x: float) -> float:
        y = (
            self.b0 * x
            + self.b1 * self.x1
            + self.b2 * self.x2
            - self.a1 * self.y1
            - self.a2 * self.y2
        )
        self.x2 = self.x1
        self.x1 = x
        self.y2 = self.y1
        self.y1 = y
        return y


# ------------------------- Inpainting helpers ------------------------


def load_inpaint_mask(path: Path, frame_w: int, frame_h: int) -> Optional[np.ndarray]:
    if path is None:
        return None
    m = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)  # expect RGBA
    if m is None:
        raise FileNotFoundError(f"Cannot read inpaint mask: {path}")
    if (m.shape[1], m.shape[0]) != (frame_w, frame_h):
        m = cv2.resize(m, (frame_w, frame_h), interpolation=cv2.INTER_NEAREST)
    if m.ndim == 2:
        alpha = np.ones_like(m, dtype=np.uint8) * 255
        rgb = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)
    elif m.shape[2] == 3:
        alpha = np.ones(m.shape[:2], dtype=np.uint8) * 255
        rgb = m
    else:
        bgr = m[:, :, :3]
        alpha = m[:, :, 3]
        rgb = bgr
    gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
    _, white = cv2.threshold(gray, 220, 255, cv2.THRESH_BINARY)
    mask = np.where((white > 0) & (alpha > 0), 255, 0).astype(np.uint8)
    return mask


# --------------------------- Frame analysis -------------------------


def analyze_frame_scaled_x(
    gray_frame: np.ndarray,
    inner_ellipse: Tuple[int, int, int, int],
    outer_ellipse: Tuple[int, int, int, int],
    masks: List[Tuple[int, int, int, int]],
    threshold_value: int,
    x_scale: float,
) -> Tuple[int, float, float]:
    """
    Process with horizontal scaling before thresholding.
    Returns (largest_component_area, cx_orig, cy_orig).
    """
    # 1) Draw ellipses on original gray
    work = gray_frame.copy()
    _fill_inner_ellipse_white(work, inner_ellipse)
    _fill_outside_outer_ellipse_white(work, outer_ellipse)

    # 2) Scale X before threshold
    H, W = work.shape[:2]
    if x_scale != 1.0:
        scaled_W = max(1, int(round(W * x_scale)))
        work_scaled = cv2.resize(work, (scaled_W, H), interpolation=cv2.INTER_LINEAR)
    else:
        work_scaled = work

    # 3) Threshold on the scaled image
    _, thr = cv2.threshold(work_scaled, int(threshold_value), 255, cv2.THRESH_BINARY)

    # 4) Apply rectangles on scaled binary image (scale x & w only)
    def scale_rect_x(rect):
        x, y, w, h = rect
        xs = int(round(x * x_scale))
        ws = int(round(w * x_scale))
        return xs, y, ws, h

    scaled_masks = [scale_rect_x(r) for r in masks]
    for r in scaled_masks:
        _fill_rect_white(thr, r)

    # 5) Opening (erode + dilate) with 2 iterations (operate on foreground=white -> invert back)
    inv = cv2.bitwise_not(thr)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    opened = cv2.morphologyEx(inv, cv2.MORPH_OPEN, kernel, iterations=2)
    thr = cv2.bitwise_not(opened)

    # 6) Largest 8-connected component among black pixels
    fg = (thr == 0).astype(np.uint8) * 255
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        fg, connectivity=8
    )
    if num_labels <= 1:
        return 0, float("nan"), float("nan")

    areas = stats[1:, cv2.CC_STAT_AREA]
    max_idx = int(np.argmax(areas)) + 1
    largest_area = int(stats[max_idx, cv2.CC_STAT_AREA])
    cx_scaled, cy = centroids[max_idx]

    # Map centroid X back to original space
    cx_orig = cx_scaled / (x_scale if x_scale != 0 else 1.0)
    return largest_area, float(cx_orig), float(cy)


# ---------------------------- Video loop ----------------------------


def open_writer_like_input(
    video_path: Path, frame_w: int, frame_h: int, fps: float
) -> cv2.VideoWriter:
    ext = video_path.suffix.lower()
    out_path = video_path.with_name(video_path.stem + "_analyzed" + ext)
    if ext == ".avi":
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
    elif ext in (".mp4", ".m4v", ".mov"):
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    else:
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
    writer = cv2.VideoWriter(str(out_path), fourcc, max(fps, 1e-3), (frame_w, frame_h))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open VideoWriter for {out_path}")
    return writer


def process_video(
    video_path: Path,
    meta: Dict,
    debug: bool = False,
    inpaint_mask_path: Optional[Path] = None,
    inpaint_radius: int = 3,
    inpaint_method: str = "telea",
) -> None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"WARNING: Could not open video: {video_path}", file=sys.stderr)
        return

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    csv_path = video_path.with_suffix(".csv")
    inner = meta["inner_ellipse"]
    outer = meta["outer_ellipse"]
    masks = meta["masks"]
    threshold_value = int(meta.get("threshold", 161))
    area_threshold = float(meta.get("area_threshold", 0.0))
    filt_params = meta.get("filter", {}) or {}
    fc = float(filt_params.get("cutoff_hz", 2.0))
    x_scale = float(meta.get("x_scale", 1.0))

    # Filter
    filt = BiquadFilter(fs=fps if fps > 0 else 30.0, fc=fc)

    # Inpainting
    binary_inpaint_mask = None
    if inpaint_mask_path is not None:
        binary_inpaint_mask = load_inpaint_mask(inpaint_mask_path, frame_w, frame_h)
    inpaint_flag = (
        cv2.INPAINT_TELEA if inpaint_method.lower() == "telea" else cv2.INPAINT_NS
    )
    inpaint_radius = max(1, int(inpaint_radius))

    # Video writer
    writer = open_writer_like_input(
        video_path, frame_w, frame_h, fps if fps > 0 else 30.0
    )

    with csv_path.open("w", newline="", encoding="utf-8") as f, tqdm(
        total=(1 if debug else (total_frames if total_frames > 0 else None)),
        unit="frame",
        desc=f"{video_path.name}{' (debug)' if debug else ''}",
        leave=False,
    ) as pbar:

        writer_csv = csv.writer(f)
        writer_csv.writerow(
            [
                "time_s",
                "num_pixels",
                "center_x",
                "center_y",
                "filtered_area",
                "inside_ring",
            ]
        )

        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            # Optional inpaint on color
            if binary_inpaint_mask is not None:
                frame = cv2.inpaint(
                    frame, binary_inpaint_mask, inpaint_radius, inpaint_flag
                )

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # Timestamp in seconds
            t_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            if not t_ms or t_ms <= 0:
                time_s = (frame_idx / fps) if fps > 0 else float("nan")
            else:
                time_s = t_ms / 1000.0

            # Analysis (x-scaling, opening, largest component)
            num_black, cx_orig, cy_orig = analyze_frame_scaled_x(
                gray,
                inner,
                outer,
                masks,
                threshold_value=threshold_value,
                x_scale=x_scale,
            )

            # Filtered area and classification
            filtered_area = float(filt.step(float(num_black)))
            if filtered_area >= area_threshold:
                label = "IN"
                color = (0, 200, 0)
                inside_ring = 1
            else:
                label = "OUT"
                color = (0, 0, 200)
                inside_ring = 0

            # Overlay
            frame_overlay = frame.copy()
            _draw_outlines(frame_overlay, inner, outer, masks)

            # Draw centroid cross ONLY IF label == IN
            if inside_ring == 1:
                _draw_centroid_cross(
                    frame_overlay, cx_orig, cy_orig, size=12, thickness=2
                )

            # IN/OUT caption + frame number (bottom-left)
            H, W = frame_overlay.shape[:2]
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = max(0.7, H / 300.0)
            thickness = max(2, int(round(H / 300.0)))
            text_org = (10, H - 10)

            # Add frame number next to the label
            label_text = f"{label} {frame_idx}"

            cv2.putText(
                frame_overlay,
                label_text,
                text_org,
                font,
                font_scale,
                (0, 0, 0),
                thickness + 2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame_overlay,
                label_text,
                text_org,
                font,
                font_scale,
                color,
                thickness,
                cv2.LINE_AA,
            )

            writer.write(frame_overlay)

            # CSV row (largest-component area; centroid in original coords)
            writer_csv.writerow(
                [
                    f"{time_s:.6f}" if np.isfinite(time_s) else "NaN",
                    num_black,
                    f"{cx_orig:.6f}" if np.isfinite(cx_orig) else "NaN",
                    f"{cy_orig:.6f}" if np.isfinite(cy_orig) else "NaN",
                    f"{filtered_area:.6f}",
                    inside_ring,
                ]
            )

            frame_idx += 1
            pbar.update(1)
            if debug:
                break

    cap.release()
    writer.release()
    print(f"Saved: {csv_path} | Video: {video_path.stem}_analyzed{video_path.suffix}")


def find_videos(directory: Path) -> List[Path]:
    """
    List input videos:
      - Prefer only .avi (as originally requested).
      - Fallback to common formats if none.
      - ALWAYS skip files whose basename ends with '_analyzed' (to avoid reprocessing outputs).
    """

    def eligible(p: Path) -> bool:
        return p.is_file() and (not p.stem.endswith("_analyzed"))

    vids = sorted(
        p for p in directory.iterdir() if p.suffix.lower() == ".avi" and eligible(p)
    )
    if not vids:
        vids = sorted(
            p
            for p in directory.iterdir()
            if p.suffix.lower() in (".avi", ".mp4", ".mov", ".m4v", ".mkv")
            and eligible(p)
        )
    return vids


# ------------------------------ CLI --------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze videos using analysis.json metadata."
    )
    parser.add_argument(
        "directory",
        type=str,
        help="Path to directory containing videos and analysis.json",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Analyze only the first frame per video and still write one-frame overlay video & CSV row.",
    )
    parser.add_argument(
        "--inpaint-mask",
        type=str,
        default=None,
        help="Path to RGBA bitmap mask. White+nontransparent = inpaint; transparent elsewhere.",
    )
    parser.add_argument(
        "--inpaint-radius",
        type=int,
        default=3,
        help="Inpaint radius (pixels). Default: 3",
    )
    parser.add_argument(
        "--inpaint-method",
        choices=["telea", "ns"],
        default="telea",
        help="Inpainting algorithm: 'telea' (fast marching) or 'ns' (Navier–Stokes). Default: telea",
    )

    args = parser.parse_args()

    directory = Path(args.directory).expanduser().resolve()
    if not directory.exists() or not directory.is_dir():
        print(f"ERROR: Not a directory: {directory}", file=sys.stderr)
        sys.exit(1)

    meta_path = directory / "analysis.json"
    if not meta_path.exists():
        print(f"ERROR: analysis.json not found in {directory}", file=sys.stderr)
        sys.exit(1)

    try:
        meta = load_metadata(meta_path)
    except Exception as e:
        print(f"ERROR: Failed to load/parse analysis.json: {e}", file=sys.stderr)
        sys.exit(1)

    videos = find_videos(directory)
    if not videos:
        print(f"No videos found in {directory}")
        sys.exit(0)

    inpaint_mask_path = Path(args.inpaint_mask) if args.inpaint_mask else None

    if inpaint_mask_path is None and (directory / "mask.bmp").exists():
        inpaint_mask_path = directory / "mask.bmp"

    for vp in tqdm(videos, desc="Processing videos", unit="video"):
        process_video(
            vp,
            meta,
            debug=args.debug,
            inpaint_mask_path=inpaint_mask_path,
            inpaint_radius=args.inpaint_radius,
            inpaint_method=args.inpaint_method,
        )


if __name__ == "__main__":
    main()
