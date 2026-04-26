#!/usr/bin/env python3
"""
Compute start-side and platform-reached-side labels from *_locations.csv files.

Only files with bounding-box columns are processed. For each valid input file,
the script resolves the matching *_results.json under nagrania/, loads the
recording's analysis.json, finds the start-line crossing and platform-reached
frame, writes one combined spreadsheet row for that recording, and saves
annotated screenshots for the resolved event frames.
"""

import argparse
import csv
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import cv2
import pandas as pd


BBOX_COLUMNS = (
    "frame",
    "rat_x1",
    "rat_y1",
    "rat_x2",
    "rat_y2",
    "platform_x1",
    "platform_y1",
    "platform_x2",
    "platform_y2",
)

OUTPUT_COLUMNS = [
    "recording",
    "file",
    "group",
    "rat",
    "trial",
    "sample_key",
    "key",
    "locations_csv",
    "results_json",
    "analysis_json",
    "starting_point_offset_px",
    "start_line_y",
    "start_cross_frame",
    "start_cross_time_s",
    "start_rat_center_x",
    "start_platform_center_x",
    "start_side",
    "platform_reached_time_s",
    "platform_reached_frame",
    "platform_reached_rat_center_x",
    "platform_reached_platform_center_x",
    "platform_reached_side",
    "start_screenshot",
    "platform_reached_screenshot",
]


@dataclass
class LocationRow:
    frame: int
    rat_center_x: float
    rat_center_y: float
    platform_center_x: float
    platform_center_y: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute side labels from *_locations.csv files."
    )
    parser.add_argument(
        "locations_dir",
        type=str,
        help="Directory containing *_locations.csv files.",
    )
    parser.add_argument(
        "--starting-point-offset-px",
        type=float,
        required=True,
        help="Offset added to analysis.json outer_ellipse.y to define start line.",
    )
    parser.add_argument(
        "--output",
        "--output-csv",
        dest="output",
        type=str,
        default=None,
        help="Optional path for the combined output (.xlsx or .csv).",
    )
    parser.add_argument(
        "--screenshots-dir",
        type=str,
        default=None,
        help="Optional directory for annotated event screenshots.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively scan locations_dir for *_locations.csv files.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print per-file processing details.",
    )
    return parser.parse_args()


def fmt_number(value: Optional[float], digits: int = 6) -> str:
    if value is None:
        return ""
    return f"{value:.{digits}f}"


def safe_float(raw: Optional[str]) -> Optional[float]:
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def safe_int(raw: Optional[str]) -> Optional[int]:
    value = safe_float(raw)
    if value is None:
        return None
    return int(round(value))


def is_bbox_schema(fieldnames: Optional[Iterable[str]]) -> bool:
    if not fieldnames:
        return False
    header = set(fieldnames)
    return all(column in header for column in BBOX_COLUMNS)


def compute_side(rat_center_x: float, platform_center_x: float) -> str:
    if rat_center_x < platform_center_x:
        return "R"
    if rat_center_x > platform_center_x:
        return "L"
    return ""


def normalize_group(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if text.lower() == "lh":
        return "LH"
    if text.lower() == "wild":
        return "wild"
    return text


def parse_recording_name_metadata(name: str) -> Dict[str, Any]:
    stem = Path(name).stem
    trial_match = re.search(
        r"(?i)(?:^|[^a-z0-9])trial[^0-9]*([0-9]+)(?:$|[^0-9])", stem
    )
    group_match = re.search(r"(?i)(?:^|[^a-z0-9])(wild|lh)(?:$|[^a-z0-9])", stem)
    rat_match = re.search(r"(?i)(?:^|[^a-z0-9])n\s*0*([0-9]+)(?:$|[^0-9])", stem)

    if not trial_match or not group_match or not rat_match:
        return {}

    trial = int(trial_match.group(1))
    rat = int(rat_match.group(1))
    group = normalize_group(group_match.group(1))
    key = f"{group}_{trial:02d}_{rat:02d}" if group is not None else None
    sample_key = f"{group}_{rat:02d}" if group is not None else None
    return {
        "trial": trial,
        "rat": rat,
        "group": group,
        "key": key,
        "sample_key": sample_key,
    }


def extract_recording_metadata(basename: str, result_data: Dict[str, Any]) -> Dict[str, Any]:
    parsed = parse_recording_name_metadata(basename)

    trial = result_data.get("trial", parsed.get("trial"))
    rat = result_data.get("rat", parsed.get("rat"))
    group = normalize_group(result_data.get("group", parsed.get("group")))
    key = result_data.get("key", parsed.get("key"))
    sample_key = f"{group}_{int(rat):02d}" if group is not None and rat is not None else ""
    file_name = result_data.get("file", f"{basename}.csv")

    return {
        "file": str(file_name) if file_name is not None else "",
        "group": group or "",
        "rat": int(rat) if rat is not None else "",
        "trial": int(trial) if trial is not None else "",
        "sample_key": sample_key,
        "key": str(key) if key is not None else "",
    }


def build_results_index(nagrania_dir: Path) -> Dict[str, List[Path]]:
    index: Dict[str, List[Path]] = {}
    for path in sorted(nagrania_dir.rglob("*_results.json")):
        basename = path.name[: -len("_results.json")]
        index.setdefault(basename, []).append(path)
    return index


def load_json(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_analysis_json(path: Path) -> Dict:
    data = load_json(path)
    outer = data.get("outer_ellipse")
    if not isinstance(outer, dict):
        raise ValueError("analysis.json missing outer_ellipse")
    if "y" not in outer:
        raise ValueError("analysis.json missing outer_ellipse.y")
    return data


def resolve_video_path(
    result_data: Dict, result_path: Path, basename: str
) -> Optional[Path]:
    avi_path_raw = result_data.get("avi_path")
    candidates: List[Path] = []

    if isinstance(avi_path_raw, str) and avi_path_raw.strip():
        candidates.append(Path(avi_path_raw))

    for suffix in (".avi", ".mp4", ".mov", ".m4v", ".mkv"):
        candidates.append(result_path.parent / f"{basename}{suffix}")

    seen = set()
    for candidate in candidates:
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


def resolve_per_frame_csv(
    result_data: Dict, result_path: Path, basename: str
) -> Optional[Path]:
    csv_path_raw = result_data.get("csv_path")
    candidates: List[Path] = []

    if isinstance(csv_path_raw, str) and csv_path_raw.strip():
        candidates.append(Path(csv_path_raw))

    candidates.append(result_path.parent / f"{basename}.csv")

    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


def load_per_frame_csv_times(path: Path) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "time_s" not in reader.fieldnames:
            raise ValueError(f"Missing time_s column in {path}")
        for frame, row in enumerate(reader):
            time_s = safe_float(row.get("time_s"))
            if time_s is None:
                continue
            rows.append({"frame": frame, "time_s": time_s})
    return rows


def parse_location_rows(path: Path) -> List[LocationRow]:
    rows: List[LocationRow] = []
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not is_bbox_schema(reader.fieldnames):
            return rows

        for row in reader:
            frame = safe_int(row.get("frame"))
            rat_x1 = safe_float(row.get("rat_x1"))
            rat_y1 = safe_float(row.get("rat_y1"))
            rat_x2 = safe_float(row.get("rat_x2"))
            rat_y2 = safe_float(row.get("rat_y2"))
            platform_x1 = safe_float(row.get("platform_x1"))
            platform_y1 = safe_float(row.get("platform_y1"))
            platform_x2 = safe_float(row.get("platform_x2"))
            platform_y2 = safe_float(row.get("platform_y2"))

            if frame is None:
                continue
            if None in (rat_x1, rat_y1, rat_x2, rat_y2):
                continue
            if None in (platform_x1, platform_y1, platform_x2, platform_y2):
                continue

            rows.append(
                LocationRow(
                    frame=frame,
                    rat_center_x=(rat_x1 + rat_x2) / 2.0,
                    rat_center_y=(rat_y1 + rat_y2) / 2.0,
                    platform_center_x=(platform_x1 + platform_x2) / 2.0,
                    platform_center_y=(platform_y1 + platform_y2) / 2.0,
                )
            )
    return rows


def find_first_start_crossing(
    rows: List[LocationRow], start_line_y: float
) -> Optional[LocationRow]:
    previous_rat_center_y: Optional[float] = None
    for row in rows:
        if previous_rat_center_y is not None:
            if previous_rat_center_y < start_line_y <= row.rat_center_y:
                return row
        previous_rat_center_y = row.rat_center_y
    return None


def find_frame_for_time(
    per_frame_rows: List[Dict[str, float]], target_time_s: float
) -> Optional[int]:
    if not per_frame_rows:
        return None
    for row in per_frame_rows:
        if row["time_s"] >= target_time_s:
            return int(row["frame"])
    return int(per_frame_rows[-1]["frame"])


def find_location_row_with_lookback(
    per_frame_rows: List[Dict[str, float]],
    rows_by_frame: Dict[int, LocationRow],
    target_time_s: float,
    max_lookback_s: float = 1.0,
) -> Tuple[Optional[int], Optional[LocationRow]]:
    if not per_frame_rows:
        return None, None

    target_index: Optional[int] = None
    for index, row in enumerate(per_frame_rows):
        if row["time_s"] >= target_time_s:
            target_index = index
            break

    if target_index is None:
        target_index = len(per_frame_rows) - 1

    min_time_s = target_time_s - max_lookback_s
    for index in range(target_index, -1, -1):
        candidate = per_frame_rows[index]
        if candidate["time_s"] < min_time_s:
            break
        frame = int(candidate["frame"])
        location_row = rows_by_frame.get(frame)
        if location_row is not None:
            return frame, location_row

    return None, None


def scan_locations_files(directory: Path, recursive: bool) -> List[Path]:
    pattern = "*_locations.csv"
    if recursive:
        return sorted(directory.rglob(pattern))
    return sorted(directory.glob(pattern))


def detect_schema(path: Path) -> str:
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if is_bbox_schema(reader.fieldnames):
            return "bbox"
        return "other"


def rect_to_ellipse_params(rect: Dict[str, float]) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    x = float(rect["x"])
    y = float(rect["y"])
    w = float(rect["w"])
    h = float(rect["h"])
    center = (int(round(x + w / 2.0)), int(round(y + h / 2.0)))
    axes = (
        max(0, int(round(w / 2.0))),
        max(0, int(round(h / 2.0))),
    )
    return center, axes


def draw_outlined_text(
    frame: "cv2.typing.MatLike",
    text: str,
    origin: Tuple[int, int],
    color: Tuple[int, int, int],
    font_scale: float = 0.7,
    thickness: int = 2,
) -> None:
    cv2.putText(
        frame,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (0, 0, 0),
        thickness + 2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def draw_point_marker(
    frame: "cv2.typing.MatLike",
    x: float,
    y: float,
    color: Tuple[int, int, int],
    label: str,
) -> None:
    px = int(round(x))
    py = int(round(y))
    cv2.circle(frame, (px, py), 8, color, thickness=2, lineType=cv2.LINE_AA)
    cv2.line(frame, (px - 12, py), (px + 12, py), color, 2, cv2.LINE_AA)
    cv2.line(frame, (px, py - 12), (px, py + 12), color, 2, cv2.LINE_AA)
    draw_outlined_text(frame, label, (px + 10, py - 10), color, font_scale=0.55)


def annotate_frame(
    frame: "cv2.typing.MatLike",
    outer_ellipse: Dict[str, float],
    start_line_y: float,
    row: LocationRow,
    event_label: str,
    side_label: str,
) -> "cv2.typing.MatLike":
    annotated = frame.copy()
    height, width = annotated.shape[:2]

    ellipse_center, ellipse_axes = rect_to_ellipse_params(outer_ellipse)
    if ellipse_axes[0] > 0 and ellipse_axes[1] > 0:
        cv2.ellipse(
            annotated,
            ellipse_center,
            ellipse_axes,
            0,
            0,
            360,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

    start_y = int(round(start_line_y))
    platform_x = int(round(row.platform_center_x))
    platform_y = int(round(row.platform_center_y))
    rat_x = int(round(row.rat_center_x))
    rat_y = int(round(row.rat_center_y))

    cv2.line(
        annotated,
        (0, start_y),
        (width - 1, start_y),
        (255, 255, 0),
        2,
        cv2.LINE_AA,
    )
    cv2.line(
        annotated,
        (0, platform_y),
        (width - 1, platform_y),
        (0, 165, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.line(
        annotated,
        (platform_x, 0),
        (platform_x, height - 1),
        (0, 165, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.line(
        annotated,
        (rat_x, rat_y),
        (rat_x, start_y),
        (255, 255, 0),
        1,
        cv2.LINE_AA,
    )
    cv2.line(
        annotated,
        (rat_x, rat_y),
        (platform_x, rat_y),
        (0, 165, 255),
        1,
        cv2.LINE_AA,
    )

    draw_point_marker(annotated, row.rat_center_x, row.rat_center_y, (0, 0, 255), "rat")
    draw_point_marker(
        annotated,
        row.platform_center_x,
        row.platform_center_y,
        (0, 255, 0),
        "platform",
    )

    text_lines = [
        event_label,
        f"frame: {row.frame}",
        f"side: {side_label or 'NA'}",
    ]
    for index, text in enumerate(text_lines):
        draw_outlined_text(
            annotated,
            text,
            (16, 30 + index * 28),
            (255, 255, 255),
        )

    return annotated


def load_video_frames(
    video_path: Path, frame_indices: List[int]
) -> Dict[int, "cv2.typing.MatLike"]:
    frames: Dict[int, "cv2.typing.MatLike"] = {}
    requested = sorted({frame for frame in frame_indices if frame >= 0})
    if not requested:
        return frames

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        return frames

    try:
        for frame_index in requested:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = capture.read()
            if ok and frame is not None:
                frames[frame_index] = frame.copy()
    finally:
        capture.release()

    return frames


def save_annotated_screenshot(
    output_path: Path,
    frame: "cv2.typing.MatLike",
    outer_ellipse: Dict[str, float],
    start_line_y: float,
    row: LocationRow,
    event_label: str,
    side_label: str,
) -> bool:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    annotated = annotate_frame(
        frame=frame,
        outer_ellipse=outer_ellipse,
        start_line_y=start_line_y,
        row=row,
        event_label=event_label,
        side_label=side_label,
    )
    return bool(cv2.imwrite(str(output_path), annotated))


def write_output_table(output_path: Path, rows: List[Dict[str, Any]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows).reindex(columns=OUTPUT_COLUMNS)

    if output_path.suffix.lower() == ".xlsx":
        with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="sides")
    elif output_path.suffix.lower() == ".csv":
        df.to_csv(output_path, index=False)
    else:
        raise ValueError(f"Output must end with .xlsx or .csv: {output_path}")


def process_locations_file(
    locations_path: Path,
    results_index: Dict[str, List[Path]],
    starting_point_offset_px: float,
    screenshots_dir: Path,
    verbose: bool = False,
) -> Tuple[str, Optional[Dict[str, Any]]]:
    basename = locations_path.name[: -len("_locations.csv")]
    matches = results_index.get(basename, [])
    if not matches:
        return "missing_result", None
    if len(matches) > 1:
        raise RuntimeError(
            f"Multiple matching results.json files for {basename}: {matches}"
        )

    result_path = matches[0]
    analysis_path = result_path.parent / "analysis.json"
    if not analysis_path.exists():
        return "missing_analysis", None

    result_data = load_json(result_path)
    recording_metadata = extract_recording_metadata(basename, result_data)
    per_frame_csv = resolve_per_frame_csv(result_data, result_path, basename)
    if per_frame_csv is None:
        return "missing_per_frame_csv", None
    video_path = resolve_video_path(result_data, result_path, basename)

    analysis_data = load_analysis_json(analysis_path)
    outer_ellipse = analysis_data["outer_ellipse"]
    start_line_y = float(outer_ellipse["y"]) + starting_point_offset_px

    per_frame_rows = load_per_frame_csv_times(per_frame_csv)
    per_frame_time_by_frame = {
        int(row["frame"]): float(row["time_s"]) for row in per_frame_rows
    }

    location_rows = parse_location_rows(locations_path)
    rows_by_frame = {row.frame: row for row in location_rows}

    start_row = find_first_start_crossing(location_rows, start_line_y)
    start_side = ""
    start_cross_frame = ""
    start_cross_time_s = ""
    start_rat_center_x = ""
    start_platform_center_x = ""
    start_screenshot = ""

    if start_row is not None:
        start_side = compute_side(start_row.rat_center_x, start_row.platform_center_x)
        start_cross_frame = str(start_row.frame)
        start_cross_time_s = fmt_number(per_frame_time_by_frame.get(start_row.frame))
        start_rat_center_x = fmt_number(start_row.rat_center_x)
        start_platform_center_x = fmt_number(start_row.platform_center_x)

    platform_reached_time = safe_float(str(result_data.get("platform_reached_time", "")))
    platform_reached_frame = ""
    platform_reached_rat_center_x = ""
    platform_reached_platform_center_x = ""
    platform_reached_side = ""
    platform_reached_screenshot = ""
    platform_row: Optional[LocationRow] = None

    if platform_reached_time is not None:
        matched_frame, platform_row = find_location_row_with_lookback(
            per_frame_rows=per_frame_rows,
            rows_by_frame=rows_by_frame,
            target_time_s=platform_reached_time,
            max_lookback_s=1.0,
        )
        if matched_frame is not None:
            platform_reached_frame = str(matched_frame)
        if platform_row is not None:
            platform_reached_rat_center_x = fmt_number(platform_row.rat_center_x)
            platform_reached_platform_center_x = fmt_number(
                platform_row.platform_center_x
            )
            platform_reached_side = compute_side(
                platform_row.rat_center_x, platform_row.platform_center_x
            )

    if video_path is not None:
        requested_frames: List[int] = []
        if start_row is not None:
            requested_frames.append(start_row.frame)
        if platform_row is not None:
            requested_frames.append(platform_row.frame)
        video_frames = load_video_frames(video_path, requested_frames)

        if start_row is not None and start_row.frame in video_frames:
            start_output_path = screenshots_dir / f"{basename}_1_start.png"
            if save_annotated_screenshot(
                output_path=start_output_path,
                frame=video_frames[start_row.frame],
                outer_ellipse=outer_ellipse,
                start_line_y=start_line_y,
                row=start_row,
                event_label="Start-line crossing",
                side_label=start_side,
            ):
                start_screenshot = str(start_output_path)

        if platform_row is not None and platform_row.frame in video_frames:
            platform_output_path = screenshots_dir / f"{basename}_2_platforn.png"
            if save_annotated_screenshot(
                output_path=platform_output_path,
                frame=video_frames[platform_row.frame],
                outer_ellipse=outer_ellipse,
                start_line_y=start_line_y,
                row=platform_row,
                event_label="Platform reached",
                side_label=platform_reached_side,
            ):
                platform_reached_screenshot = str(platform_output_path)

    output_row = {
        "recording": basename,
        "file": recording_metadata["file"],
        "group": recording_metadata["group"],
        "rat": recording_metadata["rat"],
        "trial": recording_metadata["trial"],
        "sample_key": recording_metadata["sample_key"],
        "key": recording_metadata["key"],
        "locations_csv": str(locations_path),
        "results_json": str(result_path),
        "analysis_json": str(analysis_path),
        "starting_point_offset_px": fmt_number(starting_point_offset_px),
        "start_line_y": fmt_number(start_line_y),
        "start_cross_frame": start_cross_frame,
        "start_cross_time_s": start_cross_time_s,
        "start_rat_center_x": start_rat_center_x,
        "start_platform_center_x": start_platform_center_x,
        "start_side": start_side,
        "platform_reached_time_s": (
            fmt_number(platform_reached_time) if platform_reached_time is not None else ""
        ),
        "platform_reached_frame": platform_reached_frame,
        "platform_reached_rat_center_x": platform_reached_rat_center_x,
        "platform_reached_platform_center_x": platform_reached_platform_center_x,
        "platform_reached_side": platform_reached_side,
        "start_screenshot": start_screenshot,
        "platform_reached_screenshot": platform_reached_screenshot,
    }

    if verbose:
        print(f"Prepared: {locations_path}")

    return "processed", output_row


def main() -> None:
    args = parse_args()

    locations_dir = Path(args.locations_dir).expanduser().resolve()
    if not locations_dir.exists() or not locations_dir.is_dir():
        print(f"ERROR: Not a directory: {locations_dir}", file=sys.stderr)
        sys.exit(1)

    if args.output:
        output_path = Path(args.output).expanduser().resolve()
    else:
        output_path = locations_dir / "sides.xlsx"

    if args.screenshots_dir:
        screenshots_dir = Path(args.screenshots_dir).expanduser().resolve()
    else:
        screenshots_dir = output_path.parent / f"{output_path.stem}_screenshots"
    screenshots_dir.mkdir(parents=True, exist_ok=True)

    repo_root = Path(__file__).resolve().parent
    nagrania_dir = repo_root / "nagrania"
    if not nagrania_dir.exists() or not nagrania_dir.is_dir():
        print(f"ERROR: nagrania directory not found: {nagrania_dir}", file=sys.stderr)
        sys.exit(1)

    locations_files = scan_locations_files(locations_dir, recursive=args.recursive)
    if not locations_files:
        print(f"No *_locations.csv files found in {locations_dir}")
        sys.exit(0)

    results_index = build_results_index(nagrania_dir)

    counts = {
        "processed": 0,
        "skipped_old_schema": 0,
        "skipped_missing_result": 0,
        "skipped_missing_analysis": 0,
        "skipped_missing_per_frame_csv": 0,
    }
    output_rows: List[Dict[str, Any]] = []
    missing_result_paths: List[str] = []

    for locations_path in locations_files:
        schema = detect_schema(locations_path)
        if schema != "bbox":
            counts["skipped_old_schema"] += 1
            if args.verbose:
                print(f"Skipped old/non-bbox schema: {locations_path}")
            continue

        status, output_row = process_locations_file(
            locations_path=locations_path,
            results_index=results_index,
            starting_point_offset_px=args.starting_point_offset_px,
            screenshots_dir=screenshots_dir,
            verbose=args.verbose,
        )

        if status == "processed":
            counts["processed"] += 1
            if output_row is not None:
                output_rows.append(output_row)
        elif status == "missing_result":
            counts["skipped_missing_result"] += 1
            missing_result_paths.append(str(locations_path))
            if args.verbose:
                print(f"Skipped missing results.json: {locations_path}")
        elif status == "missing_analysis":
            counts["skipped_missing_analysis"] += 1
            if args.verbose:
                print(f"Skipped missing analysis.json: {locations_path}")
        elif status == "missing_per_frame_csv":
            counts["skipped_missing_per_frame_csv"] += 1
            if args.verbose:
                print(f"Skipped missing per-frame CSV: {locations_path}")
        else:
            raise RuntimeError(f"Unexpected status for {locations_path}: {status}")

    write_output_table(output_path, output_rows)
    print(f"Saved combined output: {output_path}")
    print(f"Saved screenshots in: {screenshots_dir}")
    print(f"Processed: {counts['processed']}")
    print(f"Skipped old-schema: {counts['skipped_old_schema']}")
    print(f"Skipped missing result files: {counts['skipped_missing_result']}")
    if missing_result_paths:
        print("Missing result matches:")
        for path in missing_result_paths:
            print(f"  {path}")
    print(f"Skipped missing analysis files: {counts['skipped_missing_analysis']}")
    print(
        "Skipped missing per-frame CSV files: "
        f"{counts['skipped_missing_per_frame_csv']}"
    )


if __name__ == "__main__":
    main()
