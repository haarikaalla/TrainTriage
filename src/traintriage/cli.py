from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from .audit import audit
from .report import render_html, render_json


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="traintriage", description="Audit tabular ML data leakage and compare diagnostic model scores")
    parser.add_argument("data", type=Path, help="CSV or Parquet dataset")
    parser.add_argument("--target", required=True, help="Binary target column")
    parser.add_argument("--group", help="Entity ID for group-disjoint evaluation")
    parser.add_argument("--time", help="Prediction time column for chronological evaluation")
    parser.add_argument("--available-at", action="append", default=[], metavar="FEATURE:TIMESTAMP_COLUMN", help="Declare when a feature became available; repeatable")
    parser.add_argument("--output", type=Path, default=Path("traintriage-report.html"), help="HTML report path")
    parser.add_argument("--json", type=Path, help="Optional machine-readable JSON report path")
    parser.add_argument("--no-evaluate", action="store_true", help="Run checks without fitting diagnostic models")
    parser.add_argument("--fail-on-high", action="store_true", help="Exit 1 if a high-severity finding exists")
    args = parser.parse_args(argv)
    try:
        if args.data.suffix.lower() == ".csv":
            df = pd.read_csv(args.data)
        elif args.data.suffix.lower() in (".parquet", ".pq"):
            df = pd.read_parquet(args.data)
        else:
            parser.error("Data must be a .csv, .parquet, or .pq file")
        availability = {}
        for spec in args.available_at:
            if ":" not in spec:
                parser.error("--available-at must be FEATURE:TIMESTAMP_COLUMN")
            feature, stamp = spec.split(":", 1)
            availability[feature] = stamp
        result = audit(df, args.target, group=args.group, time=args.time, available_at=availability, evaluate=not args.no_evaluate)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(render_html(result), encoding="utf-8")
        if args.json:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(render_json(result), encoding="utf-8")
        print(f"{len(result['findings'])} finding(s). Report: {args.output}")
        return int(args.fail_on_high and any(f["severity"] == "high" for f in result["findings"]))
    except (OSError, ValueError, ImportError) as exc:
        print(f"traintriage: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
