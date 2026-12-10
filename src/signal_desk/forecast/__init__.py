"""Forecast contract, trailing baseline, walk-forward evaluation, and market shock pipeline."""

from signal_desk.forecast.baseline import compute_past_only_base_rate, compute_trailing_baseline
from signal_desk.forecast.contract import (
    EVENT_DEFINITION,
    RETURN_BASIS,
    build_event_definition,
    create_forecast_record,
    estimate_end_session,
)
from signal_desk.forecast.evaluator import evaluate_walk_forward, score_forecasts
from signal_desk.forecast.shock import (
    PriorAnalysisState,
    apply_market_shock,
    apply_market_shock_with_artifacts,
    apply_market_shock_with_debate,
)

__all__ = [
    "EVENT_DEFINITION",
    "PriorAnalysisState",
    "RETURN_BASIS",
    "apply_market_shock",
    "apply_market_shock_with_artifacts",
    "apply_market_shock_with_debate",
    "build_event_definition",
    "compute_past_only_base_rate",
    "compute_trailing_baseline",
    "create_forecast_record",
    "estimate_end_session",
    "evaluate_walk_forward",
    "score_forecasts",
]
