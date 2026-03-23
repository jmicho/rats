#!/usr/bin/env python3
"""
prepare_dataset.py

Recursively finds all *_results.json files and builds a wide dataset:

Identity extraction:
- Require taxonomy fields stored in each JSON: group, rat, trial
- sample_key is derived as: <group>_<zero-padded-rat>

Row key:
- sample taxonomy (group + rat; all trials for the same sample end up in one row)

Per-trial columns (tX where X is the trial number):
- platform_reached_tX (1 if platform_reached_time exists, else 0)
- platform_reached_latency_tX
- entered_wallzone_tX (1 if number_of_entries > 0, else 0)
- first_real_entry_latency_tX
- number_of_entries_tX
- time_spent_inside_tX

Optional averaging across session (trial) ranges:
- Provide one or more --avg-session-range arguments, each formatted: first_session,last_session
- For each provided range X,Y (inclusive), add averaged columns with suffix: tX_to_tY

Missing output values:
- Empty output cells are replaced with a configurable fallback value.
- Use --missing-value to set it (default: 999).

IMPORTANT UPDATE (per your request):
- When averaging is enabled, DO NOT include the individual per-trial columns for trials that fall inside
  any averaged range. (I.e., trials covered by any avg range are excluded from the per-trial section.)

Averaging behavior:
- Mean computed over trials in the specified inclusive range.
- Missing values (None / NaN / absent trial) are ignored.
- If all values are missing in the range -> result is None.

Sorting:
- Rows sorted by group, then rat ascending.
- Columns ordered as:
    sample_key, group, rat,
    then remaining (non-averaged) trials ascending (metric order fixed),
    then avg ranges ascending by (first,last) (metric order fixed).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd


METRICS_ORDER = [
    "platform_reached_latency",
    "first_real_entry_latency",
    "number_of_entries",
    "time_spent_inside",
]


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def compute_first_real_entry_latency(data: Dict[str, Any]) -> Optional[float]:
    try:
        stored = data.get("first_real_entry_latency", None)
        if stored is not None and not pd.isna(stored):
            return float(stored)
    except Exception:
        pass

    fr = data.get("first_real_entry_time", None)
    ast = data.get("analysis_start_time", None)
    if fr is None or ast is None:
        return None
    try:
        return float(fr) - float(ast)
    except Exception:
        return None


def compute_platform_reached_latency_value(data: Dict[str, Any]) -> Optional[float]:
    v = data.get("platform_reached_latency", None)
    if v is None:
        return None
    try:
        return float(v)
    except Exception:
        return None


def compute_platform_reached_time_value(data: Dict[str, Any]) -> Optional[float]:
    v = data.get("platform_reached_time", None)
    if v is None:
        return None
    try:
        return float(v)
    except Exception:
        return None


def parse_avg_range(s: str) -> Tuple[int, int]:
    parts = [p.strip() for p in s.split(",")]
    if len(parts) != 2:
        raise ValueError(
            f"Invalid range '{s}'. Expected format: first_session,last_session"
        )
    try:
        a = int(parts[0])
        b = int(parts[1])
    except ValueError as e:
        raise ValueError(f"Invalid range '{s}'. Sessions must be integers.") from e
    if a <= 0 or b <= 0:
        raise ValueError(f"Invalid range '{s}'. Sessions must be positive integers.")
    if a > b:
        raise ValueError(f"Invalid range '{s}'. first_session must be <= last_session.")
    return a, b


def mean_ignore_missing(values: List[Any]) -> Optional[float]:
    nums: List[float] = []
    for v in values:
        if v is None:
            continue
        try:
            fv = float(v)
        except Exception:
            continue
        if pd.isna(fv):
            continue
        nums.append(fv)
    if not nums:
        return None
    return float(sum(nums) / len(nums))


def normalize_group(value: Any) -> str:
    s = str(value).strip()
    if not s:
        raise ValueError("Group cannot be empty.")
    if s.lower() == "lh":
        return "LH"
    if s.lower() == "wild":
        return "wild"
    raise ValueError(f"Unsupported group value: {value!r}")


def parse_int_field(value: Any, field_name: str) -> int:
    try:
        return int(value)
    except Exception as e:
        raise ValueError(f"Invalid {field_name} value: {value!r}") from e


def extract_sample_identity(
    path: Path, data: Dict[str, Any]
) -> Tuple[Tuple[str, int], Dict[str, Any], int]:
    if "rat" not in data:
        raise ValueError(f"Missing required taxonomy field 'rat' in {path}")
    if "trial" not in data:
        raise ValueError(f"Missing required taxonomy field 'trial' in {path}")
    if "group" not in data:
        raise ValueError(f"Missing required taxonomy field 'group' in {path}")

    rat = parse_int_field(data["rat"], "rat")
    trial = parse_int_field(data["trial"], "trial")
    group = normalize_group(data["group"])

    sample_key = f"{group}_{rat:02d}"
    identity = (group, rat)
    metadata = {
        "sample_key": sample_key,
        "group": group,
        "rat": rat,
    }
    return identity, metadata, trial


def metric_exists_label(value: Any) -> int:
    if value is None:
        return 0
    try:
        return 0 if pd.isna(value) else 1
    except Exception:
        return 1


def entered_wallzone_label(value: Any) -> int:
    if value is None:
        return 0
    try:
        if pd.isna(value):
            return 0
        return 1 if float(value) > 0 else 0
    except Exception:
        return 0


def parse_missing_value(value: str) -> Any:
    s = value.strip()
    if re.fullmatch(r"[+-]?\d+", s):
        return int(s)
    try:
        return float(s)
    except ValueError:
        return s


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Prepare wide dataset from *_results.json files."
    )
    parser.add_argument(
        "input_root", type=str, help="Root directory to search recursively."
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default="*_results.json",
        help="Glob pattern (default: *_results.json).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="dataset.xlsx",
        help="Output (.xlsx or .csv). Default: dataset.xlsx",
    )
    parser.add_argument(
        "--sheet-name",
        type=str,
        default="dataset",
        help="Excel sheet name (default: dataset).",
    )
    parser.add_argument(
        "--avg-session-range",
        action="append",
        default=[],
        metavar="FIRST,LAST",
        help=(
            "Add averaged columns across sessions (trials) in inclusive range FIRST..LAST. "
            "May be provided multiple times. Example: --avg-session-range 1,5 --avg-session-range 6,10"
        ),
    )
    parser.add_argument(
        "--missing-value",
        type=parse_missing_value,
        default=999,
        help="Fallback value used for empty output cells (default: 999).",
    )

    args = parser.parse_args()

    root = Path(args.input_root).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        raise SystemExit(f"Input root does not exist or is not a directory: {root}")

    result_paths = sorted([p for p in root.rglob(args.pattern) if p.is_file()])
    if not result_paths:
        print(f"No files found under {root} matching pattern: {args.pattern}")
        return 0

    try:
        avg_ranges = [parse_avg_range(s) for s in args.avg_session_range]
    except ValueError as e:
        raise SystemExit(str(e))

    # Determine which trials are "covered" by any avg range (these will be excluded from per-trial columns)
    covered_trials: set[int] = set()
    for a, b in avg_ranges:
        covered_trials.update(range(a, b + 1))

    # data_map[(group, rat)][trial] = metrics
    data_map: Dict[Tuple[str, int], Dict[int, Dict[str, Any]]] = {}
    sample_metadata: Dict[Tuple[str, int], Dict[str, Any]] = {}
    failures = 0

    for p in result_paths:
        try:
            data = load_json(p)
            sample_id, metadata, trial_n = extract_sample_identity(p, data)

            metrics = {
                "platform_reached_time": compute_platform_reached_time_value(data),
                "platform_reached_latency": compute_platform_reached_latency_value(
                    data
                ),
                "first_real_entry_latency": compute_first_real_entry_latency(data),
                "number_of_entries": data.get("number_of_entries", None),
                "time_spent_inside": data.get("time_spent_inside", None),
            }

            if metrics["number_of_entries"] is not None:
                try:
                    metrics["number_of_entries"] = int(metrics["number_of_entries"])
                except Exception:
                    pass
            if metrics["time_spent_inside"] is not None:
                try:
                    metrics["time_spent_inside"] = float(metrics["time_spent_inside"])
                except Exception:
                    pass

            data_map.setdefault(sample_id, {})
            sample_metadata.setdefault(sample_id, metadata)

            if sample_metadata[sample_id] != metadata:
                raise ValueError(
                    f"Inconsistent taxonomy for sample {sample_id}: {p}"
                )

            if trial_n in data_map[sample_id]:
                group, rat = sample_id
                raise ValueError(
                    f"Duplicate entry for group={group}, rat={rat}, trial {trial_n}: {p}"
                )
            data_map[sample_id][trial_n] = metrics

        except Exception as e:
            failures += 1
            print(f"ERROR parsing {p}: {e}")

    if not data_map:
        print("No usable rows were parsed.")
        return 1

    all_trials_present = sorted(
        {trial for trials in data_map.values() for trial in trials.keys()}
    )

    # Trials we will expose as individual columns (exclude covered)
    non_averaged_trials = [t for t in all_trials_present if t not in covered_trials]

    # Build rows
    rows: List[Dict[str, Any]] = []
    for sample_id in sorted(data_map.keys(), key=lambda x: (x[0], x[1])):
        row: Dict[str, Any] = dict(sample_metadata[sample_id])

        # Per-trial columns ONLY for non-averaged trials
        for t in non_averaged_trials:
            tm = data_map[sample_id].get(t)
            platform_reached_time = (
                None if tm is None else tm.get("platform_reached_time")
            )
            platform_reached_latency = (
                None if tm is None else tm.get("platform_reached_latency")
            )
            row[f"platform_reached_t{t}"] = metric_exists_label(
                platform_reached_time
            )
            row[f"platform_reached_latency_t{t}"] = platform_reached_latency
            number_of_entries = None if tm is None else tm.get("number_of_entries")
            first_real_entry_latency = (
                None if tm is None else tm.get("first_real_entry_latency")
            )
            row[f"entered_wallzone_t{t}"] = entered_wallzone_label(
                number_of_entries
            )
            row[f"first_real_entry_latency_t{t}"] = first_real_entry_latency
            row[f"number_of_entries_t{t}"] = number_of_entries
            row[f"time_spent_inside_t{t}"] = (
                None if tm is None else tm.get("time_spent_inside")
            )

        # Averaged columns for requested ranges
        for a, b in sorted(avg_ranges, key=lambda x: (x[0], x[1])):
            trials_in_range = list(range(a, b + 1))
            platform_reached_time_vals: List[Any] = []
            for t in trials_in_range:
                tm = data_map[sample_id].get(t)
                platform_reached_time_vals.append(
                    None if tm is None else tm.get("platform_reached_time")
                )
            averaged_platform_reached_time = mean_ignore_missing(
                platform_reached_time_vals
            )
            row[f"platform_reached_t{a}_to_t{b}"] = metric_exists_label(
                averaged_platform_reached_time
            )

            for metric in METRICS_ORDER:
                vals: List[Any] = []
                for t in trials_in_range:
                    tm = data_map[sample_id].get(t)
                    value = None if tm is None else tm.get(metric)
                    vals.append(value)
                averaged_value = mean_ignore_missing(vals)
                if metric == "number_of_entries":
                    row[f"entered_wallzone_t{a}_to_t{b}"] = entered_wallzone_label(
                        averaged_value
                    )
                row[f"{metric}_t{a}_to_t{b}"] = averaged_value

        rows.append(row)

    df = (
        pd.DataFrame(rows)
        .sort_values(["group", "rat"], ascending=[True, True])
        .reset_index(drop=True)
    )

    # Column order: taxonomy columns, then non-averaged trials asc, then avg ranges asc
    ordered_cols: List[str] = ["sample_key", "group", "rat"]

    for t in non_averaged_trials:
        ordered_cols += [
            f"platform_reached_t{t}",
            f"platform_reached_latency_t{t}",
            f"entered_wallzone_t{t}",
            f"first_real_entry_latency_t{t}",
            f"number_of_entries_t{t}",
            f"time_spent_inside_t{t}",
        ]

    for a, b in sorted(avg_ranges, key=lambda x: (x[0], x[1])):
        ordered_cols += [
            f"platform_reached_t{a}_to_t{b}",
            f"platform_reached_latency_t{a}_to_t{b}",
            f"entered_wallzone_t{a}_to_t{b}",
            f"first_real_entry_latency_t{a}_to_t{b}",
            f"number_of_entries_t{a}_to_t{b}",
            f"time_spent_inside_t{a}_to_t{b}",
        ]

    df = df.reindex(columns=ordered_cols)
    df = df.where(pd.notna(df), args.missing_value)

    out_path = Path(args.output).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if out_path.suffix.lower() == ".xlsx":
        with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name=args.sheet_name)
    elif out_path.suffix.lower() == ".csv":
        df.to_csv(out_path, index=False)
    else:
        raise SystemExit("Output must end with .xlsx or .csv")

    print(
        f"Wrote dataset with {len(df)} row(s) and {len(df.columns)} column(s) to: {out_path}"
    )
    if failures:
        print(f"Warnings: {failures} file(s) failed to parse and were skipped.")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
