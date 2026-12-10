"""Zero-leakage trailing empirical base-rate and momentum baseline."""

from __future__ import annotations

import math


def _is_valid_price(value: float) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0.0


def compute_past_only_base_rate(
    symbol_closes: list[float],
    bench_closes: list[float],
    as_of_idx: int,
    horizon: int = 20,
) -> float:
    """Compute Laplace-smoothed empirical outperformance rate using ONLY indices <= as_of_idx."""
    if len(symbol_closes) != len(bench_closes):
        raise ValueError("symbol_closes and bench_closes must have identical length")
    if as_of_idx < 0 or as_of_idx >= len(symbol_closes):
        raise ValueError(f"as_of_idx={as_of_idx} out of bounds for length {len(symbol_closes)}")
    if horizon < 1:
        raise ValueError("horizon must be >= 1")

    # Strictly slice up to as_of_idx so future data cannot be touched.
    s = symbol_closes[: as_of_idx + 1]
    b = bench_closes[: as_of_idx + 1]

    outcomes: list[float] = []
    for t in range(0, len(s) - horizon):
        end_t = t + horizon
        # Guarantee end_t <= as_of_idx by construction of s/b slice
        if not (_is_valid_price(s[t]) and _is_valid_price(s[end_t]) and _is_valid_price(b[t]) and _is_valid_price(b[end_t])):
            continue
        stock_ret = (s[end_t] / s[t]) - 1.0
        bench_ret = (b[end_t] / b[t]) - 1.0
        outcomes.append(1.0 if stock_ret > bench_ret else 0.0)

    if not outcomes:
        return 0.50
    return (sum(outcomes) + 1.0) / (len(outcomes) + 2.0)


def compute_trailing_baseline(
    symbol_closes: list[float],
    bench_closes: list[float],
    as_of_idx: int,
    horizon: int = 20,
    lookback: int = 20,
) -> float:
    """Compute a shrunk trailing outperformance probability in [0.05, 0.95] with zero future leakage.

    Uses only observations with index <= as_of_idx. Combines:
    1. Empirical completed-window outperformance base rate (with Beta(2, 2) shrinkage toward 0.50).
    2. Shrunk trailing `lookback`-session relative excess return signal.
    """
    if len(symbol_closes) != len(bench_closes):
        raise ValueError("symbol_closes and bench_closes must have identical length")
    if as_of_idx < 0 or as_of_idx >= len(symbol_closes):
        raise ValueError(f"as_of_idx={as_of_idx} out of bounds for length {len(symbol_closes)}")
    if horizon < 1 or lookback < 1:
        raise ValueError("horizon and lookback must be >= 1")

    # Structurally isolate past observations only (strictly <= as_of_idx).
    s = symbol_closes[: as_of_idx + 1]
    b = bench_closes[: as_of_idx + 1]

    outcomes: list[float] = []
    for t in range(0, len(s) - horizon):
        end_t = t + horizon
        if not (_is_valid_price(s[t]) and _is_valid_price(s[end_t]) and _is_valid_price(b[t]) and _is_valid_price(b[end_t])):
            continue
        stock_ret = (s[end_t] / s[t]) - 1.0
        bench_ret = (b[end_t] / b[t]) - 1.0
        outcomes.append(1.0 if stock_ret > bench_ret else 0.0)

    empirical_rate = (sum(outcomes) + 2.0) / (len(outcomes) + 4.0) if outcomes else 0.50

    momentum_signal = 0.50
    if as_of_idx >= lookback:
        start_idx = as_of_idx - lookback
        if (
            _is_valid_price(s[start_idx])
            and _is_valid_price(s[as_of_idx])
            and _is_valid_price(b[start_idx])
            and _is_valid_price(b[as_of_idx])
        ):
            trail_stock = (s[as_of_idx] / s[start_idx]) - 1.0
            trail_bench = (b[as_of_idx] / b[start_idx]) - 1.0
            trail_excess = trail_stock - trail_bench
            momentum_signal = 0.50 + 0.18 * math.tanh(trail_excess / 0.08)

    blended = 0.65 * empirical_rate + 0.35 * momentum_signal
    return round(max(0.05, min(0.95, blended)), 6)
