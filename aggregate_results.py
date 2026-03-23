#!/usr/bin/env python3
"""
Aggregate per-trial *_results.json files into a single XLSX.

Recursively searches an input directory for JSON files matching "*_results.json",
extracts key fields, and writes an Excel workbook with one sheet ("results")
containing one row per file.

Extracted columns:
- results_json_path (full path)
- file (original CSV filename, if present in JSON)
- key
- group
- rat
- trial
- drop_time
- release_time
- analysis_start_time
- analysis_end_time
- platform_reached_latency
- platform_reached (1 if platform_reached_time exists, else 0)
- first_real_entry_time
- first_real_entry_latency
- entered_wallzone (1 if number_of_entries > 0, else 0)
- number_of_entries
- time_spent_inside
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd


FIELDS = [
    "key",
    "group",
    "rat",
    "trial",
    "drop_time",
    "release_time",
    "analysis_start_time",
    "analysis_end_time",
    "platform_reached_latency",
    "platform_reached",
    "first_real_entry_time",
    "first_real_entry_latency",
    "entered_wallzone",
    "number_of_entries",
    "time_spent_inside",
]


def platform_reached_flag(value: Any) -> int:
    if value is None:
        return 0
    try:
        return 0 if pd.isna(value) else 1
    except Exception:
        return 1


def entered_wallzone_flag(value: Any) -> int:
    if value is None:
        return 0
    try:
        if pd.isna(value):
            return 0
        return 1 if float(value) > 0 else 0
    except Exception:
        return 0


def load_one(json_path: Path) -> Dict[str, Any]:
    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    row: Dict[str, Any] = {
        "results_json_path": str(json_path.resolve()),
        "file": data.get("file", None),
    }

    for k in FIELDS:
        if k in ("platform_reached", "entered_wallzone"):
            continue
        row[k] = data.get(k, None)

    row["platform_reached"] = platform_reached_flag(
        data.get("platform_reached_time", None)
    )
    row["entered_wallzone"] = entered_wallzone_flag(
        row.get("number_of_entries")
    )

    return row


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Aggregate *_results.json files into an XLSX."
    )
    parser.add_argument(
        "input_root", type=str, help="Root directory to search recursively."
    )
    parser.add_argument(
        "--output",
        type=str,
        default="aggregated_results.xlsx",
        help="Output XLSX filename or path (default: aggregated_results.xlsx in CWD).",
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default="*_results.json",
        help="Glob pattern used for matching result JSON files (default: *_results.json).",
    )
    parser.add_argument(
        "--sheet-name",
        type=str,
        default="results",
        help="Excel sheet name (default: results).",
    )

    args = parser.parse_args()

    root = Path(args.input_root).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        raise SystemExit(f"Input root does not exist or is not a directory: {root}")

    json_paths = sorted(root.rglob(args.pattern))
    if not json_paths:
        print(f"No files found under {root} matching pattern: {args.pattern}")
        return 0

    rows: List[Dict[str, Any]] = []
    failures = 0

    for p in json_paths:
        try:
            rows.append(load_one(p))
        except Exception as e:
            failures += 1
            print(f"ERROR reading {p}: {e}")

    if not rows:
        print("No rows collected (all files failed to parse).")
        return 1

    df = pd.DataFrame(rows)

    ordered_cols = ["results_json_path", "file"] + FIELDS
    df = df.reindex(columns=ordered_cols)

    out_path = Path(args.output).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Write XLSX
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name=args.sheet_name)

    print(f"Wrote {len(df)} rows to: {out_path}")
    if failures:
        print(f"Warnings: {failures} file(s) failed to parse and were skipped.")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
