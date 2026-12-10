"""Walk-forward backtest evaluator and Brier calibration scoring."""

from __future__ import annotations

import math
from datetime import date, datetime, time, timezone
from typing import Optional

from sklearn.metrics import brier_score_loss

from signal_desk.forecast.baseline import (
    _is_valid_price,
    compute_past_only_base_rate,
    compute_trailing_baseline,
)
from signal_desk.forecast.contract import estimate_end_session
from signal_desk.models import EvaluationStatus, EvaluationSummary, ResolvedForecast


def score_forecasts(
    resolved: list[ResolvedForecast],
    *,
    min_sample_size: int = 1,
) -> EvaluationSummary:
    """Compute exact Brier score and past-only/naive reference scores from resolved forecasts."""
    if not resolved:
        return EvaluationSummary(
            brier_score=None,
            reference_50_brier=None,
            base_rate_brier=None,
            sample_size=0,
            unresolved_count=0,
            abstained_count=0,
            date_range=None,
            evaluation_status=EvaluationStatus.NO_FORECASTS,
            notes="No forecasts available for evaluation.",
        )

    abstained_count = sum(1 for item in resolved if item.abstained)
    unresolved_count = sum(1 for item in resolved if not item.resolved and not item.abstained)
    scored = [
        item
        for item in resolved
        if item.resolved
        and not item.abstained
        and item.probability is not None
        and item.outcome is not None
    ]
    sample_size = len(scored)

    min_date = min(item.start_session for item in resolved)
    max_date = max(item.end_session for item in resolved)
    date_range = f"{min_date.isoformat()} to {max_date.isoformat()}"

    if sample_size == 0:
        status = (
            EvaluationStatus.PENDING_RESOLUTION
            if unresolved_count > 0
            else EvaluationStatus.INSUFFICIENT_SAMPLE
        )
        return EvaluationSummary(
            brier_score=None,
            reference_50_brier=None,
            base_rate_brier=None,
            sample_size=0,
            unresolved_count=unresolved_count,
            abstained_count=abstained_count,
            date_range=date_range,
            evaluation_status=status,
            notes="Zero resolved non-abstained forecasts; Brier score withheld.",
        )

    if sample_size < min_sample_size:
        return EvaluationSummary(
            brier_score=None,
            reference_50_brier=None,
            base_rate_brier=None,
            sample_size=sample_size,
            unresolved_count=unresolved_count,
            abstained_count=abstained_count,
            date_range=date_range,
            evaluation_status=EvaluationStatus.INSUFFICIENT_SAMPLE,
            notes=f"Resolved sample size {sample_size} is below minimum required ({min_sample_size}).",
        )

    scored_sorted = sorted(scored, key=lambda r: (r.start_session, r.end_session))
    eval_min_date = min(item.start_session for item in scored_sorted)
    eval_max_date = max(item.end_session for item in scored_sorted)
    eval_date_range = f"{eval_min_date.isoformat()} to {eval_max_date.isoformat()}"
    y_true = [int(item.outcome) for item in scored_sorted if item.outcome is not None]
    y_prob = [float(item.probability) for item in scored_sorted if item.probability is not None]
    ref_50_prob = [0.5] * sample_size

    # Use stored past-only baseline_probability when present; otherwise symbol-scoped expanding rate.
    base_probs: list[float] = []
    prior_resolved: list[ResolvedForecast] = []
    for item in scored_sorted:
        if item.baseline_probability is not None:
            base_probs.append(float(item.baseline_probability))
        else:
            strictly_prior = [
                p.outcome
                for p in prior_resolved
                if p.symbol == item.symbol
                and p.end_session <= item.start_session
                and p.outcome is not None
            ]
            if strictly_prior:
                base_probs.append((sum(strictly_prior) + 1.0) / (len(strictly_prior) + 2.0))
            else:
                base_probs.append(0.5)
        prior_resolved.append(item)

    model_brier = float(brier_score_loss(y_true, y_prob))
    ref_50_brier = float(brier_score_loss(y_true, ref_50_prob))
    base_brier = float(brier_score_loss(y_true, base_probs))

    return EvaluationSummary(
        brier_score=round(model_brier, 6),
        reference_50_brier=round(ref_50_brier, 6),
        base_rate_brier=round(base_brier, 6),
        sample_size=sample_size,
        unresolved_count=unresolved_count,
        abstained_count=abstained_count,
        date_range=eval_date_range,
        evaluation_status=EvaluationStatus.EVALUATED,
        notes=(
            f"Evaluated {sample_size} non-overlapping resolved forecasts "
            f"({unresolved_count} unresolved, {abstained_count} abstained)."
        ),
    )


def evaluate_walk_forward(
    symbol: str,
    dates: list[date],
    stock_closes: list[float],
    bench_closes: list[float],
    horizon: int = 20,
    min_train_obs: int = 40,
    *,
    step: Optional[int] = None,
    benchmark: str = "^NSEI",
    min_sample_size: int = 1,
) -> tuple[list[ResolvedForecast], EvaluationSummary]:
    """Run purged/non-overlapping walk-forward evaluation with zero future leakage.

    At each forecast index `k >= min_train_obs`:
    - Baseline training uses ONLY completed targets `(t, t + horizon)` with `t + horizon <= k`.
    - Evaluation steps by `max(horizon, step or horizon)` so realized outcomes do not overlap.
    """
    if not (len(dates) == len(stock_closes) == len(bench_closes)):
        raise ValueError("dates, stock_closes, and bench_closes must have equal length")
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    if min_train_obs < 1:
        raise ValueError("min_train_obs must be >= 1")

    for i in range(1, len(dates)):
        if dates[i] <= dates[i - 1]:
            raise ValueError("dates must be strictly increasing in chronological order")

    n = len(dates)
    if n <= min_train_obs:
        return [], EvaluationSummary(
            brier_score=None,
            reference_50_brier=None,
            base_rate_brier=None,
            sample_size=0,
            unresolved_count=0,
            abstained_count=0,
            date_range=f"{dates[0].isoformat()} to {dates[-1].isoformat()}" if dates else None,
            evaluation_status=EvaluationStatus.INSUFFICIENT_SAMPLE,
            notes=f"Available sessions ({n}) <= min_train_obs ({min_train_obs}); walk-forward skipped.",
        )

    step_size = max(horizon, step) if step is not None else horizon
    resolved_list: list[ResolvedForecast] = []

    for k in range(min_train_obs, n, step_size):
        start_d = dates[k]
        issued_dt = datetime.combine(start_d, time(10, 0), tzinfo=timezone.utc)
        fc_id = f"wf-{symbol.lower()}-{start_d.isoformat()}"

        prob = compute_trailing_baseline(
            stock_closes,
            bench_closes,
            as_of_idx=k,
            horizon=horizon,
            lookback=horizon,
        )
        base_prob = compute_past_only_base_rate(
            stock_closes,
            bench_closes,
            as_of_idx=k,
            horizon=horizon,
        )

        end_idx = k + horizon
        if end_idx >= n:
            est_end = estimate_end_session(start_d, horizon_sessions=horizon)
            remaining = end_idx - (n - 1)
            resolved_list.append(
                ResolvedForecast(
                    forecast_id=fc_id,
                    symbol=symbol,
                    benchmark=benchmark,
                    issued_at=issued_dt,
                    start_session=start_d,
                    end_session=est_end,
                    probability=prob,
                    baseline_probability=round(base_prob, 6),
                    abstained=False,
                    resolved=False,
                    resolution_status="unresolved",
                    resolution_note=f"Horizon open: {remaining} trading session(s) remaining.",
                )
            )
            continue

        end_d = dates[end_idx]
        s0, s1 = stock_closes[k], stock_closes[end_idx]
        b0, b1 = bench_closes[k], bench_closes[end_idx]
        if not (
            _is_valid_price(s0)
            and _is_valid_price(s1)
            and _is_valid_price(b0)
            and _is_valid_price(b1)
        ):
            resolved_list.append(
                ResolvedForecast(
                    forecast_id=fc_id,
                    symbol=symbol,
                    benchmark=benchmark,
                    issued_at=issued_dt,
                    start_session=start_d,
                    end_session=end_d,
                    probability=None,
                    baseline_probability=round(base_prob, 6),
                    abstained=True,
                    resolved=False,
                    resolution_status="abstained",
                    resolution_note="Abstained due to missing or non-positive close price.",
                )
            )
            continue

        stock_ret = (s1 / s0) - 1.0
        bench_ret = (b1 / b0) - 1.0
        excess_ret = stock_ret - bench_ret
        if not math.isfinite(excess_ret):
            resolved_list.append(
                ResolvedForecast(
                    forecast_id=fc_id,
                    symbol=symbol,
                    benchmark=benchmark,
                    issued_at=issued_dt,
                    start_session=start_d,
                    end_session=end_d,
                    probability=None,
                    baseline_probability=round(base_prob, 6),
                    abstained=True,
                    resolved=False,
                    resolution_status="abstained",
                    resolution_note="Abstained due to non-finite return.",
                )
            )
            continue

        outcome: int = 1 if excess_ret > 1e-12 else 0
        brier = (prob - outcome) ** 2
        resolved_list.append(
            ResolvedForecast(
                forecast_id=fc_id,
                symbol=symbol,
                benchmark=benchmark,
                issued_at=issued_dt,
                start_session=start_d,
                end_session=end_d,
                probability=prob,
                baseline_probability=round(base_prob, 6),
                abstained=False,
                stock_return=round(stock_ret, 6),
                benchmark_return=round(bench_ret, 6),
                excess_return=round(excess_ret, 6),
                outcome=1 if outcome == 1 else 0,
                resolved=True,
                brier_score=round(brier, 6),
                resolution_status="resolved",
                resolution_note="Tie resolves to 0." if excess_ret <= 1e-12 else None,
            )
        )

    summary = score_forecasts(resolved_list, min_sample_size=min_sample_size)
    return resolved_list, summary
