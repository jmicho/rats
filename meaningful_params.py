#!/usr/bin/env python3
"""
Process detour-trial CSV files and write per-file timing results to JSON.

Update requested:
- analysis_end_time / platform_reached_time are taken directly from matched result*.csv 'end_time'
- platform_reached_latency is computed as: end_time - release_time
- if result*.csv end_time is missing/-1, fallback analysis_end_time is used so window metrics are still computed

Also includes:
- platform_reached_latency_from_first_entry = platform_reached_time - first_real_entry_time, else None

Additional update requested:
- Extract params from CSV filename and include in results:
    - trial (trial X)
    - rat (nX)
    - group (wild or LH)
    - key = group + "_" + zero-padded-trial + "_" + zero-padded-rat
  Example: Detour_trial 15_wild_m_n2.csv -> trial=15, rat=2, group=wild, key=wild_15_02
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Optional, Tuple, List, Dict

import pandas as pd


def _first_time_where(
    df: pd.DataFrame, time_col: str, mask: pd.Series
) -> Optional[float]:
    hits = df.loc[mask, time_col]
    if hits.empty:
        return None
    return float(hits.iloc[0])


def _analysis_start_index(
    df: pd.DataFrame, *, time_col: str, analysis_start_time: float
) -> Optional[int]:
    idxs = df.index[df[time_col].ge(analysis_start_time)]
    if len(idxs) == 0:
        return None
    return int(idxs[0])


def _analysis_end_index_inclusive(
    df: pd.DataFrame, *, time_col: str, analysis_end_time: float
) -> Optional[int]:
    idxs = df.index[df[time_col].le(analysis_end_time)]
    if len(idxs) == 0:
        return None
    return int(idxs[-1])


def _normalize_recording_value(v: Any) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return ""
    s = str(v).strip().replace("\\", "/")
    while s.endswith("/"):
        s = s[:-1]
    return s.lower()


def _debounce_blips_between_same_state(
    times: List[float],
    states: List[int],
    *,
    min_state_change_duration: float,
) -> List[int]:
    n = len(states)
    if n == 0:
        return []

    runs: List[Dict[str, Any]] = []
    cur_state = int(states[0])
    runs.append({"start": 0, "start_time": float(times[0]), "state": cur_state})

    for i in range(1, n):
        s = int(states[i])
        if s != cur_state:
            cur_state = s
            runs.append({"start": i, "start_time": float(times[i]), "state": cur_state})

    changed = True
    while changed and len(runs) >= 3:
        changed = False
        for i in range(1, len(runs) - 1):
            prev_run = runs[i - 1]
            mid_run = runs[i]
            next_run = runs[i + 1]

            if (
                prev_run["state"] == next_run["state"]
                and mid_run["state"] != prev_run["state"]
            ):
                mid_dur = float(next_run["start_time"] - mid_run["start_time"])
                if mid_dur < float(min_state_change_duration):
                    next_run["start"] = prev_run["start"]
                    next_run["start_time"] = prev_run["start_time"]
                    del runs[i]
                    del runs[i - 1]
                    changed = True
                    break

    filtered = [0] * n
    for r_idx, r in enumerate(runs):
        start = int(r["start"])
        end = int(runs[r_idx + 1]["start"]) if r_idx + 1 < len(runs) else n
        st = int(r["state"])
        for j in range(start, end):
            filtered[j] = st

    return filtered


def _extract_trial_rat_group_key(csv_path: Path) -> Dict[str, Any]:
    """
    Extract:
      - trial from "trial X"
      - group from "wild" or "LH"
      - rat from "nX"
    Example: Detour_trial 15_wild_m_n2.csv -> trial=15, rat=2, group=wild, key=wild_15_02

    Notes:
    - Accepts separators like space/underscore/hyphen.
    - Case-insensitive matching.
    - Rat can be n2, n02, n 2, etc.
    """
    name = csv_path.stem  # no ".csv"

    # Use non-alphanumeric boundaries so '_' and ' ' work as separators.
    trial_m = re.search(r"(?i)(?:^|[^a-z0-9])trial[^0-9]*([0-9]+)(?:$|[^0-9])", name)
    group_m = re.search(r"(?i)(?:^|[^a-z0-9])(wild|lh)(?:$|[^a-z0-9])", name)
    rat_m = re.search(r"(?i)(?:^|[^a-z0-9])n\s*0*([0-9]+)(?:$|[^a-z0-9])", name)

    if not trial_m or not group_m or not rat_m:
        raise ValueError(
            f"{csv_path.name}: could not parse trial/group/rat from filename. "
            f"Expected patterns like 'trial 15', 'wild|LH', and 'n2'."
        )

    trial = int(trial_m.group(1))
    rat = int(rat_m.group(1))
    group_raw = group_m.group(1)

    group = "LH" if group_raw.lower() == "lh" else "wild"

    trial_str = str(trial).zfill(2)
    rat_str = str(rat).zfill(2)
    key = f"{group}_{trial_str}_{rat_str}"

    return {"trial": trial, "rat": rat, "group": group, "key": key}


def load_all_result_csv_rows(root: Path) -> pd.DataFrame:
    paths = sorted([p for p in root.rglob("result*.csv") if p.is_file()])
    if not paths:
        raise ValueError(f"No 'result*.csv' files found under {root}")

    dfs: List[pd.DataFrame] = []
    for p in paths:
        df = pd.read_csv(p)
        missing = [c for c in ("recording", "end_time") if c not in df.columns]
        if missing:
            raise ValueError(f"{p}: missing required columns: {missing}")
        df = df[["recording", "end_time"]].copy()
        df["__source_result_csv"] = str(p.resolve())
        dfs.append(df)

    out = pd.concat(dfs, ignore_index=True)
    out["recording_norm"] = out["recording"].apply(_normalize_recording_value)
    out["end_time"] = pd.to_numeric(out["end_time"], errors="coerce")
    # Convention: end_time == -1 means missing value.
    out.loc[out["end_time"] == -1, "end_time"] = float("nan")
    return out


def _find_result_row_for_avi(results_df: pd.DataFrame, avi_path: Path) -> pd.Series:
    avi_name = avi_path.name.lower()
    avi_stem = avi_path.stem.lower()

    def basename_norm(s: str) -> str:
        if not s:
            return ""
        return Path(s).name.lower()

    rec = results_df["recording_norm"]
    rec_base = rec.apply(basename_norm)

    mask = (
        (rec == avi_name)
        | (rec == avi_stem)
        | (rec_base == avi_name)
        | (rec_base == avi_stem)
    )

    matches = results_df.loc[mask]
    if matches.empty:
        raise ValueError(
            f"No matching row in aggregated result*.csv data for avi='{avi_path}'. "
            f"Tried matching by name/stem against 'recording' values."
        )
    if len(matches) > 1:
        examples = (
            matches[["recording", "end_time", "__source_result_csv"]]
            .head(10)
            .to_dict("records")
        )
        raise ValueError(
            f"Ambiguous match for avi='{avi_path}'. Found {len(matches)} matching rows. "
            f"First matches: {examples}"
        )
    return matches.iloc[0]


def _compute_metrics_in_window(
    df: pd.DataFrame,
    *,
    time_col: str,
    inside_col: str,
    analysis_start_time: float,
    analysis_end_time: float,
    min_state_change_duration: float,
) -> Tuple[Optional[float], int, float, List[Dict[str, Any]]]:
    df = df.sort_values(time_col, kind="mergesort").reset_index(drop=True)

    start_idx = _analysis_start_index(
        df, time_col=time_col, analysis_start_time=analysis_start_time
    )
    if start_idx is None:
        return None, 0, 0.0, []

    end_idx = _analysis_end_index_inclusive(
        df, time_col=time_col, analysis_end_time=analysis_end_time
    )
    if end_idx is None or end_idx < start_idx:
        return None, 0, 0.0, []

    seg = df.iloc[start_idx : end_idx + 1].reset_index(drop=True)

    seg_times = seg[time_col].astype(float).to_list()
    seg_inside_raw = seg[inside_col].fillna(0).astype(int).to_list()

    seg_inside = _debounce_blips_between_same_state(
        seg_times,
        seg_inside_raw,
        min_state_change_duration=min_state_change_duration,
    )

    first_real_entry_time = None
    for t, s in zip(seg_times, seg_inside):
        if s == 1:
            first_real_entry_time = float(t)
            break

    dts: List[float] = []
    for j, t in enumerate(seg_times):
        if j > 0:
            dt = float(t - seg_times[j - 1])
        else:
            if start_idx == 0:
                dt = 0.0
            else:
                prev_time = float(df.at[start_idx - 1, time_col])
                dt = float(t - prev_time)
        if dt < 0 or pd.isna(dt):
            dt = 0.0
        dts.append(dt)

    time_spent_inside = 0.0
    for dt, s in zip(dts, seg_inside):
        if s == 1:
            time_spent_inside += dt

    if len(seg_inside) == 0:
        number_of_entries = 0
    else:
        number_of_entries = 1 if seg_inside[0] == 1 else 0
        for i in range(1, len(seg_inside)):
            if seg_inside[i - 1] == 0 and seg_inside[i] == 1:
                number_of_entries += 1

    ring_events: List[Dict[str, Any]] = []
    if len(seg_inside) > 0 and seg_inside[0] == 1:
        ring_events.append({"event_type": "enter", "time": float(seg_times[0])})

    for i in range(1, len(seg_inside)):
        prev, cur = seg_inside[i - 1], seg_inside[i]
        if prev == 0 and cur == 1:
            ring_events.append({"event_type": "enter", "time": float(seg_times[i])})
        elif prev == 1 and cur == 0:
            ring_events.append({"event_type": "leave", "time": float(seg_times[i])})

    return (
        first_real_entry_time,
        int(number_of_entries),
        float(time_spent_inside),
        ring_events,
    )


def process_csv(
    csv_path: Path,
    avi_path: Path,
    *,
    results_df: pd.DataFrame,
    time_col: str,
    inside_col: str,
    release_time_delta: float,
    analysis_start_time_delta: float,
    result_end_time_subtract_s: float,
    min_state_change_duration: float,
    missing_latency_fallback_subtract_s: float,
) -> dict[str, Any]:
    df = pd.read_csv(csv_path)

    # Extract trial/rat/group/key from CSV filename
    meta = _extract_trial_rat_group_key(csv_path)

    if time_col not in df.columns:
        raise ValueError(f"{csv_path}: missing required column '{time_col}'")
    if inside_col not in df.columns:
        raise ValueError(f"{csv_path}: missing required column '{inside_col}'")

    df = df.copy()
    df[time_col] = pd.to_numeric(df[time_col], errors="coerce")
    df[inside_col] = pd.to_numeric(df[inside_col], errors="coerce")
    df = df.dropna(subset=[time_col])
    df[inside_col] = df[inside_col].fillna(0)

    if df.empty:
        raise ValueError(f"{csv_path}: no valid rows after parsing '{time_col}'")

    last_frame_time = float(df[time_col].max())

    match_row = _find_result_row_for_avi(results_df, avi_path)
    end_time_from_csv = pd.to_numeric(match_row.get("end_time", None), errors="coerce")
    if not pd.isna(end_time_from_csv) and float(end_time_from_csv) == -1.0:
        end_time_from_csv = float("nan")

    end_time_missing = pd.isna(end_time_from_csv)
    if end_time_missing:
        analysis_end_time = float(
            last_frame_time - float(missing_latency_fallback_subtract_s)
        )
        if analysis_end_time < 0:
            analysis_end_time = 0.0
        platform_reached_time = None
        latency_source = "fallback_last_frame_minus_subtract"
    else:
        platform_reached_time = float(end_time_from_csv)
        analysis_end_time = float(end_time_from_csv) - float(result_end_time_subtract_s)
        latency_source = "end_time_from_result_csv"

    drop_time = _first_time_where(df, time_col, df[inside_col].eq(1))

    if drop_time is None:
        release_time = None
        analysis_start_time = None
        platform_reached_latency = None
        latency_source = "unavailable_no_drop_time"
        first_real_entry_time = None
        number_of_entries = 0
        time_spent_inside = 0.0
        ring_events: List[Dict[str, Any]] = []
    else:
        release_time = float(drop_time + release_time_delta)
        analysis_start_time = float(release_time + analysis_start_time_delta)
        if end_time_missing and analysis_end_time < analysis_start_time:
            analysis_end_time = float(last_frame_time)
            if analysis_end_time < analysis_start_time:
                analysis_end_time = float(analysis_start_time)

        if analysis_end_time is None or platform_reached_time is None:
            platform_reached_latency = None
        else:
            platform_reached_latency = float(platform_reached_time - release_time)
            latency_source = "end_time_minus_release_time"

        if analysis_end_time is None:
            first_real_entry_time = None
            number_of_entries = 0
            time_spent_inside = 0.0
            ring_events = []
        else:
            first_real_entry_time, number_of_entries, time_spent_inside, ring_events = (
                _compute_metrics_in_window(
                    df,
                    time_col=time_col,
                    inside_col=inside_col,
                    analysis_start_time=analysis_start_time,
                    analysis_end_time=analysis_end_time,
                    min_state_change_duration=min_state_change_duration,
                )
            )

    if platform_reached_time is None or first_real_entry_time is None:
        platform_reached_latency_from_first_entry = None
    else:
        platform_reached_latency_from_first_entry = float(
            platform_reached_time - first_real_entry_time
        )

    return {
        "file": csv_path.name,
        # extracted from filename
        "trial": meta["trial"],
        "rat": meta["rat"],
        "group": meta["group"],
        "key": meta["key"],
        "csv_path": str(csv_path.resolve()),
        "avi_path": str(avi_path.resolve()),
        "platform_reached_latency": platform_reached_latency,
        "platform_reached_latency_source": latency_source,
        "platform_reached_time": platform_reached_time,
        "platform_reached_latency_from_first_entry": platform_reached_latency_from_first_entry,
        "last_frame_time": float(last_frame_time),
        "drop_time": drop_time,
        "release_time": release_time,
        "analysis_start_time": analysis_start_time,
        "analysis_end_time": analysis_end_time,
        "first_real_entry_time": first_real_entry_time,
        "first_real_entry_latency": (
            first_real_entry_time - analysis_start_time
            if first_real_entry_time is not None and analysis_start_time is not None
            else None
        ),
        "number_of_entries": int(number_of_entries),
        "time_spent_inside": float(time_spent_inside),
        "ring_events": ring_events,
        "units": "seconds_from_video_start",
        "parameters": {
            "time_column": time_col,
            "inside_column": inside_col,
            "release_time_delta": float(release_time_delta),
            "analysis_start_time_delta": float(analysis_start_time_delta),
            "result_end_time_subtract_s": float(result_end_time_subtract_s),
            "min_state_change_duration": float(min_state_change_duration),
            "missing_latency_fallback_subtract_s": float(
                missing_latency_fallback_subtract_s
            ),
        },
        "result_csv_match": {
            "recording": match_row.get("recording", None),
            "end_time": (
                None
                if pd.isna(end_time_from_csv)
                else float(end_time_from_csv)
            ),
            "__source_result_csv": match_row.get("__source_result_csv", None),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compute timing results for detour-trial CSV files."
    )
    parser.add_argument(
        "input_dir",
        type=str,
        help="Root directory to search recursively for CSV files.",
    )
    parser.add_argument(
        "--time-col",
        type=str,
        default="time_s",
        help="Name of time column (default: time_s).",
    )
    parser.add_argument(
        "--inside-col",
        type=str,
        default="inside_ring",
        help="Name of inside column (default: inside_ring).",
    )
    parser.add_argument(
        "--release-time-delta",
        type=float,
        default=1.0,
        help="Seconds to add to drop_time to compute release_time (default: 1.0).",
    )
    parser.add_argument(
        "--analysis-start-time-delta",
        type=float,
        default=1.0,
        help="Seconds to add to release_time to compute analysis_start_time (default: 1.0).",
    )
    parser.add_argument(
        "--result-end-time-subtract-s",
        type=float,
        default=0.65,
        help=(
            "Subtract this value from result*.csv end_time when it is used as "
            "analysis_end_time (default: 0.65)."
        ),
    )
    parser.add_argument(
        "--min-state-change-duration",
        type=float,
        default=0.25,
        help="Discard blip segments shorter than this (seconds).",
    )
    parser.add_argument(
        "--missing-latency-fallback-subtract-s",
        type=float,
        default=5.0,
        help=(
            "If result*.csv end_time is missing/-1, fallback analysis_end_time is "
            "(last_frame_time - this). If that is before analysis_start_time, "
            "use last_frame_time."
        ),
    )
    parser.add_argument(
        "--csv-pattern",
        type=str,
        default="*.csv",
        help="Glob pattern for CSV discovery (default: *.csv).",
    )

    args = parser.parse_args()

    root = Path(args.input_dir).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        raise SystemExit(
            f"Input directory does not exist or is not a directory: {root}"
        )

    results_df = load_all_result_csv_rows(root)
    print(
        f"Loaded {len(results_df)} rows from result*.csv files, "
        f"{results_df['__source_result_csv'].nunique()} source file(s)."
    )

    all_csvs = sorted(
        [
            p
            for p in root.rglob(args.csv_pattern)
            if p.is_file() and p.suffix.lower() == ".csv"
        ]
    )
    trial_csvs: List[Path] = []
    for p in all_csvs:
        if re.fullmatch(r"(?i)result.*\.csv", p.name):
            continue
        if p.name.lower().endswith("_results.csv"):
            continue
        trial_csvs.append(p)

    if not trial_csvs:
        print(f"No trial CSV files found under {root}")
        return 0

    failures = 0
    processed = 0

    for csv_path in trial_csvs:
        avi_path = csv_path.with_suffix(".avi")
        if not avi_path.exists():
            continue

        try:
            result = process_csv(
                csv_path,
                avi_path,
                results_df=results_df,
                time_col=args.time_col,
                inside_col=args.inside_col,
                release_time_delta=args.release_time_delta,
                analysis_start_time_delta=args.analysis_start_time_delta,
                result_end_time_subtract_s=args.result_end_time_subtract_s,
                min_state_change_duration=args.min_state_change_duration,
                missing_latency_fallback_subtract_s=args.missing_latency_fallback_subtract_s,
            )

            out_path = csv_path.with_name(f"{csv_path.stem}_results.json")
            with out_path.open("w", encoding="utf-8") as f:
                json.dump(result, f, indent=2, ensure_ascii=False)

            processed += 1
            print(f"Wrote: {out_path}")
        except Exception as e:
            failures += 1
            print(f"ERROR processing {csv_path}: {e}")

    if processed == 0:
        print("No CSV files were processed (none had a matching .avi).")
        return 0

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
