"""Headless CLI entrypoint for running the Signal in the Noise research desk pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from signal_desk.config import DeskSettings, _load_json_or_path
from signal_desk.models import RunMode, WatchlistConfig
from signal_desk.pipeline import export_bundle_json, export_summary_csv, run_desk_pipeline


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="signal-desk",
        description="Run the Signal in the Noise AI equity research desk headlessly.",
    )
    parser.add_argument(
        "--mode",
        choices=[m.value for m in RunMode],
        default=None,
        help="Execution mode override (fixture, replay, live). Defaults to SIGNAL_DESK_MODE / fixture.",
    )
    parser.add_argument(
        "--watchlist-json",
        default=None,
        help="Optional path to WatchlistConfig JSON file or inline JSON payload.",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=None,
        help="Optional forecast horizon in trading sessions (overrides SIGNAL_DESK_HORIZON_SESSIONS).",
    )
    parser.add_argument(
        "--output-json",
        default=None,
        help="Write full AnalysisBundle JSON to path (or '-' for stdout).",
    )
    parser.add_argument(
        "--output-csv",
        default=None,
        help="Write summary CSV to path (or '-' for stdout).",
    )
    parser.add_argument(
        "--persist-run",
        action="store_true",
        help="Persist AnalysisBundle JSON into DeskSettings.runs_dir.",
    )
    return parser


def _write_output(target: str, payload: str) -> None:
    if target == "-":
        sys.stdout.write(payload)
        if not payload.endswith("\n"):
            sys.stdout.write("\n")
    else:
        out_path = Path(target)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload, encoding="utf-8")


def main(argv: Optional[list[str]] = None) -> int:
    """Execute the headless desk pipeline and emit structured outputs."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    settings = DeskSettings.from_env()
    updates: dict[str, object] = {}
    if args.mode is not None:
        updates["mode"] = RunMode(args.mode)
    if args.watchlist_json is not None:
        wl = _load_json_or_path(args.watchlist_json, WatchlistConfig, settings.project_root)
        if wl is not None:
            updates["watchlist"] = wl
    if args.horizon is not None:
        updates["horizon_sessions"] = args.horizon
    if updates:
        settings = settings.model_copy(update=updates)

    result = run_desk_pipeline(settings, persist_run=args.persist_run)
    bundle = result.bundle

    if args.output_json:
        _write_output(args.output_json, export_bundle_json(result))
    if args.output_csv:
        _write_output(args.output_csv, export_summary_csv(result))

    stdout_taken = args.output_json == "-" or args.output_csv == "-"
    if not stdout_taken:
        summary = {
            "analysis_id": bundle.metadata.analysis_id,
            "mode": bundle.metadata.mode.value,
            "snapshot_id": bundle.metadata.snapshot_id,
            "benchmark": settings.watchlist.benchmark.symbol,
            "horizon_sessions": settings.horizon_sessions,
            "forecasts": [
                {
                    "symbol": fc.symbol,
                    "probability": fc.probability,
                    "abstained": fc.abstained,
                    "baseline_probability": fc.baseline_probability,
                }
                for fc in bundle.forecasts
            ],
            "portfolio_nav": bundle.portfolio.nav if bundle.portfolio else None,
            "portfolio_currency": settings.portfolio.currency,
            "warnings": result.market_context.warnings,
        }
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
