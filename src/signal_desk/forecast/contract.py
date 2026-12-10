"""Falsifiable 20-trading-session forecast contract and resolution rules.

Contract Rules:
- Event: "stock close-to-close return exceeds NIFTY50 over next 20 trading sessions"
- Return basis: close_to_close_excess_over_benchmark = (S[t+H]/S[t] - 1) - (B[t+H]/B[t] - 1).
- Start/end session convention: start_session is trading session `t` close; end_session is
  trading session `t + horizon_sessions` close (or weekday estimate when horizon has not elapsed).
- Tie rule: Exact ties (excess_return == 0.0) resolve to outcome=0 ("exceeds" is strict >).
- Corporate-action & missing-session rule: Adjusted close series are expected when available;
  missing/zero/non-finite closes or truncated horizons remain unresolved rather than interpolated.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Optional

from signal_desk.models import ForecastRecord, RunMode

EVENT_DEFINITION = "stock close-to-close return exceeds NIFTY50 over next 20 trading sessions"
RETURN_BASIS = "close_to_close_excess_over_benchmark"


def build_event_definition(
    benchmark_name: str = "NIFTY 50",
    horizon_sessions: int = 20,
) -> str:
    """Build dynamic falsifiable event definition from benchmark name and horizon."""
    return (
        f"stock close-to-close return exceeds {benchmark_name} "
        f"over next {horizon_sessions} trading sessions"
    )


def estimate_end_session(
    start_session: date,
    horizon_sessions: int = 20,
    trading_dates: list[date] | None = None,
) -> date:
    """Resolve exact `horizon_sessions` trading day forward if known, else estimate weekdays."""
    if horizon_sessions < 1:
        raise ValueError("horizon_sessions must be >= 1")

    if trading_dates:
        future = [d for d in trading_dates if d > start_session]
        if len(future) >= horizon_sessions:
            return future[horizon_sessions - 1]

    cursor = start_session
    added = 0
    while added < horizon_sessions:
        cursor += timedelta(days=1)
        if cursor.weekday() < 5:
            added += 1
    return cursor


def create_forecast_record(
    *,
    symbol: str,
    analysis_id: str,
    snapshot_id: str,
    start_session: date,
    probability: Optional[float],
    rationale: str,
    evidence_ids: list[str],
    benchmark: str = "^NSEI",
    version: int = 1,
    horizon_sessions: int = 20,
    end_session: Optional[date] = None,
    trading_dates: list[date] | None = None,
    mode: RunMode = RunMode.FIXTURE,
    abstained: bool = False,
    abstention_reason: Optional[str] = None,
    baseline_probability: Optional[float] = None,
    method_version: str = "v1.0",
    forecast_id: Optional[str] = None,
    issued_at: Optional[datetime] = None,
    event_definition: str = EVENT_DEFINITION,
    return_basis: str = RETURN_BASIS,
) -> ForecastRecord:
    """Create a versioned, immutable ForecastRecord adhering to contract invariants."""
    resolved_end = end_session or estimate_end_session(
        start_session=start_session,
        horizon_sessions=horizon_sessions,
        trading_dates=trading_dates,
    )
    resolved_id = forecast_id or f"fc-{symbol.lower()}-{analysis_id[:12]}-v{version}"
    resolved_issued = issued_at or datetime.now(timezone.utc)

    clean_prob = None if abstained else probability
    if clean_prob is not None:
        clean_prob = round(float(clean_prob), 6)

    clean_baseline = (
        round(float(baseline_probability), 6)
        if baseline_probability is not None
        else None
    )

    return ForecastRecord(
        forecast_id=resolved_id,
        analysis_id=analysis_id,
        version=version,
        event_definition=event_definition,
        symbol=symbol,
        benchmark=benchmark,
        issued_at=resolved_issued,
        horizon_sessions=horizon_sessions,
        start_session=start_session,
        end_session=resolved_end,
        return_basis=return_basis,
        snapshot_id=snapshot_id,
        method_version=method_version,
        mode=mode,
        probability=clean_prob,
        abstained=abstained,
        abstention_reason=abstention_reason,
        evidence_ids=list(dict.fromkeys(evidence_ids)),
        rationale=rationale,
        baseline_probability=clean_baseline,
    )
