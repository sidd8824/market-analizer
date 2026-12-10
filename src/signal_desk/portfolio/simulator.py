"""Deterministic long-only INR paper portfolio simulator and risk rule engine."""

from __future__ import annotations

import math
from datetime import datetime
from typing import Iterable

from signal_desk.models import (
    AssetSpec,
    ForecastRecord,
    FreshnessStatus,
    PortfolioConfig,
    PortfolioHolding,
    PortfolioState,
    RuleAdjustment,
)

_STALE_STATUSES = {FreshnessStatus.STALE, FreshnessStatus.UNKNOWN}
_WEIGHT_TOL = 1e-9


def _latest_forecasts_by_symbol(forecasts: Iterable[ForecastRecord]) -> dict[str, ForecastRecord]:
    """Keep the latest forecast version per symbol in deterministic first-seen order."""
    latest: dict[str, ForecastRecord] = {}
    for fc in forecasts:
        existing = latest.get(fc.symbol)
        if existing is None:
            latest[fc.symbol] = fc
            continue
        if (fc.version, fc.issued_at) >= (existing.version, existing.issued_at):
            latest[fc.symbol] = fc
    return latest


def propose_weights_from_forecasts(
    forecasts: list[ForecastRecord],
    config: PortfolioConfig,
) -> dict[str, float]:
    """Convert directional forecast probabilities into raw proposed equity weights.

    Abstained forecasts and probabilities <= 0.50 receive 0.0 weight (long-only).
    Probabilities > 0.50 map linearly to upside conviction ``2.0 * (p - 0.50)``
    before risk caps are applied by ``rebalance_portfolio``. If the sum of raw
    weights exceeds 1.0, weights are scaled proportionally so total <= 1.0.
    """
    _ = config  # Config validated/accepted for consistent portfolio pipeline interface.
    latest = _latest_forecasts_by_symbol(forecasts)
    raw_weights: dict[str, float] = {}

    for symbol, fc in latest.items():
        if fc.abstained or fc.probability is None or fc.probability <= 0.50:
            raw_weights[symbol] = 0.0
        else:
            raw_weights[symbol] = min(1.0, max(0.0, (fc.probability - 0.50) * 2.0))

    total = sum(raw_weights.values())
    if total > 1.0 + 1e-12:
        raw_weights = {sym: w / total for sym, w in raw_weights.items()}

    return raw_weights


def _resolve_as_of(
    as_of: datetime | None,
    quotes: dict[str, tuple[float, FreshnessStatus, datetime | None]],
    prior_state: PortfolioState | None,
) -> datetime | None:
    if as_of is not None:
        return as_of
    timestamps = [ts for _, _, ts in quotes.values() if ts is not None]
    if timestamps:
        return max(timestamps)
    return prior_state.as_of if prior_state is not None else None


def _add_unique(items: list[str], value: str) -> None:
    if value not in items:
        items.append(value)


def rebalance_portfolio(
    proposed_weights: dict[str, float],
    assets: dict[str, AssetSpec],
    quotes: dict[str, tuple[float, FreshnessStatus, datetime | None]],
    config: PortfolioConfig,
    prior_state: PortfolioState | None = None,
    as_of: datetime | None = None,
) -> PortfolioState:
    """Rebalance a long-only INR paper portfolio under deterministic risk rules.

    Execution order:
    1. Value prior holdings (or starting cash) against quotes; update HWM & drawdown.
    2. Handle missing or STALE/UNKNOWN quotes deterministically (block new/increased
       exposure, record ``stale_symbols`` and ``valuation_notes``).
    3. Enforce hard rules in order and log every change in ``rule_adjustments``:
       a) ``max_position_weight`` (single-symbol cap)
       b) ``max_sector_weight`` (sector aggregate cap)
       c) ``drawdown_trigger`` (block new risk & enforce ``drawdown_cash_floor``)
    4. Convert weights to whole share counts via flooring so risk caps are never
       breached by rounding, keeping residual capital in cash.
    """
    for sym, weight in proposed_weights.items():
        if weight < -_WEIGHT_TOL or weight > 1.0 + _WEIGHT_TOL:
            raise ValueError(f"Proposed weight for {sym} must be in [0.0, 1.0], got {weight}")

    resolved_as_of = _resolve_as_of(as_of, quotes, prior_state)
    stale_symbols: list[str] = []
    valuation_notes: list[str] = []
    rule_adjustments: list[RuleAdjustment] = []

    prior_holdings_map: dict[str, PortfolioHolding] = {}
    prior_valued_mv: dict[str, float] = {}
    prior_prices: dict[str, tuple[float, FreshnessStatus, datetime | None]] = {}

    if prior_state is None:
        current_nav = float(config.starting_cash)
        high_water_mark = float(config.starting_cash)
    else:
        for h in prior_state.holdings:
            prior_holdings_map[h.symbol] = h
            quote = quotes.get(h.symbol)
            if quote is not None and quote[0] > 0.0:
                q_price, q_freshness, q_ts = float(quote[0]), quote[1], quote[2]
                prior_prices[h.symbol] = (q_price, q_freshness, q_ts)
                prior_valued_mv[h.symbol] = h.shares * q_price
                if q_freshness in _STALE_STATUSES:
                    _add_unique(stale_symbols, h.symbol)
                    valuation_notes.append(
                        f"{h.symbol}: valued {h.shares:g} shares at {q_freshness.value} quote "
                        f"{q_price:.2f} {config.currency}; exposure increases blocked."
                    )
            else:
                prior_prices[h.symbol] = (h.price, FreshnessStatus.STALE, h.price_timestamp)
                prior_valued_mv[h.symbol] = h.shares * h.price
                _add_unique(stale_symbols, h.symbol)
                valuation_notes.append(
                    f"{h.symbol}: quote missing; held prior valuation price {h.price:.2f} "
                    f"{config.currency} (flagged STALE) and blocked rebalance."
                )

        current_nav = float(prior_state.cash) + sum(prior_valued_mv.values())
        high_water_mark = max(float(prior_state.high_water_mark), current_nav)

    drawdown = (
        max(0.0, min(1.0, (high_water_mark - current_nav) / high_water_mark))
        if high_water_mark > 0.0
        else 0.0
    )

    prior_weights_mtm: dict[str, float] = {
        sym: (mv / current_nav if current_nav > 0.0 else 0.0)
        for sym, mv in prior_valued_mv.items()
    }

    # Preserve deterministic symbol ordering: proposed keys first, then prior-only holdings.
    ordered_symbols: list[str] = list(proposed_weights.keys())
    for sym in prior_holdings_map:
        if sym not in proposed_weights:
            ordered_symbols.append(sym)

    working_weights: dict[str, float] = {}
    eligible_symbols: list[str] = []
    for sym in ordered_symbols:
        w = min(1.0, max(0.0, float(proposed_weights.get(sym, 0.0))))
        asset = assets.get(sym)
        if asset is None or asset.is_benchmark:
            if w > _WEIGHT_TOL:
                rule_adjustments.append(
                    RuleAdjustment(
                        symbol=sym,
                        proposed_weight=w,
                        accepted_weight=0.0,
                        rule_name="asset_eligibility",
                        reason=f"Excluded {sym}: unknown symbol or benchmark index cannot be held.",
                    )
                )
            continue
        working_weights[sym] = w
        eligible_symbols.append(sym)

    # Quote freshness & missing-quote guard.
    locked_missing_symbols: set[str] = set()
    for sym in eligible_symbols:
        quote = quotes.get(sym)
        has_valid_quote = quote is not None and quote[0] > 0.0
        prior_w = prior_weights_mtm.get(sym, 0.0)

        if not has_valid_quote:
            _add_unique(stale_symbols, sym)
            if sym in prior_holdings_map:
                locked_missing_symbols.add(sym)
                if abs(working_weights[sym] - prior_w) > _WEIGHT_TOL:
                    prev = working_weights[sym]
                    working_weights[sym] = prior_w
                    rule_adjustments.append(
                        RuleAdjustment(
                            symbol=sym,
                            proposed_weight=prev,
                            accepted_weight=prior_w,
                            rule_name="missing_quote_hold",
                            reason=(
                                f"Missing quote for existing holding {sym}; held prior position "
                                f"weight {prior_w:.2%} at stale fallback price."
                            ),
                        )
                    )
            else:
                valuation_notes.append(
                    f"{sym}: quote missing; blocked opening new equity position."
                )
                if working_weights[sym] > _WEIGHT_TOL:
                    prev = working_weights[sym]
                    working_weights[sym] = 0.0
                    rule_adjustments.append(
                        RuleAdjustment(
                            symbol=sym,
                            proposed_weight=prev,
                            accepted_weight=0.0,
                            rule_name="stale_quote_block",
                            reason=f"Missing quote for {sym}; blocked opening position.",
                        )
                    )
        else:
            q_price, q_freshness, _ = quote  # type: ignore[misc]
            if q_freshness in _STALE_STATUSES:
                _add_unique(stale_symbols, sym)
                if sym not in prior_holdings_map:
                    valuation_notes.append(
                        f"{sym}: quote is {q_freshness.value} ({q_price:.2f} {config.currency}); "
                        "blocked increasing exposure."
                    )
                if working_weights[sym] > prior_w + _WEIGHT_TOL:
                    prev = working_weights[sym]
                    working_weights[sym] = prior_w
                    rule_adjustments.append(
                        RuleAdjustment(
                            symbol=sym,
                            proposed_weight=prev,
                            accepted_weight=prior_w,
                            rule_name="stale_quote_block",
                            reason=(
                                f"Quote for {sym} is {q_freshness.value}; blocked increasing "
                                f"exposure from {prior_w:.2%} to {prev:.2%}."
                            ),
                        )
                    )

    # Rule 1: max_position_weight
    for sym in eligible_symbols:
        if working_weights[sym] > config.max_position_weight + 1e-12:
            if sym in locked_missing_symbols:
                valuation_notes.append(
                    f"{sym}: weight {working_weights[sym]:.2%} exceeds max_position_weight "
                    f"({config.max_position_weight:.2%}) but cannot trade without live quote."
                )
                continue
            prev = working_weights[sym]
            working_weights[sym] = config.max_position_weight
            rule_adjustments.append(
                RuleAdjustment(
                    symbol=sym,
                    proposed_weight=prev,
                    accepted_weight=config.max_position_weight,
                    rule_name="max_position_weight",
                    reason=(
                        f"Capped {sym} from {prev:.2%} to {config.max_position_weight:.2%} "
                        "single-position limit."
                    ),
                )
            )

    # Rule 2: max_sector_weight
    sector_groups: dict[str, list[str]] = {}
    for sym in eligible_symbols:
        sector_groups.setdefault(assets[sym].sector, []).append(sym)

    for sector, sector_syms in sector_groups.items():
        sector_total = sum(working_weights[s] for s in sector_syms)
        if sector_total > config.max_sector_weight + 1e-12:
            locked_sector = sum(
                working_weights[s] for s in sector_syms if s in locked_missing_symbols
            )
            tradeable_syms = [
                s
                for s in sector_syms
                if s not in locked_missing_symbols and working_weights[s] > _WEIGHT_TOL
            ]
            tradeable_total = sum(working_weights[s] for s in tradeable_syms)
            target_tradeable = max(0.0, config.max_sector_weight - locked_sector)
            if tradeable_total > _WEIGHT_TOL:
                scale = min(1.0, target_tradeable / tradeable_total)
                for s in tradeable_syms:
                    prev = working_weights[s]
                    new_w = prev * scale
                    if abs(prev - new_w) > 1e-12:
                        working_weights[s] = new_w
                        rule_adjustments.append(
                            RuleAdjustment(
                                symbol=s,
                                proposed_weight=prev,
                                accepted_weight=new_w,
                                rule_name="max_sector_weight",
                                reason=(
                                    f"Scaled {s} in sector '{sector}' from {prev:.2%} to "
                                    f"{new_w:.2%} to enforce {config.max_sector_weight:.2%} "
                                    f"sector cap (sector total was {sector_total:.2%})."
                                ),
                            )
                        )

    # Long-only total weight cap (sum <= 1.0)
    total_equity = sum(working_weights.values())
    if total_equity > 1.0 + 1e-12:
        locked_total = sum(
            working_weights[s] for s in eligible_symbols if s in locked_missing_symbols
        )
        tradeable_syms = [
            s
            for s in eligible_symbols
            if s not in locked_missing_symbols and working_weights[s] > _WEIGHT_TOL
        ]
        tradeable_total = sum(working_weights[s] for s in tradeable_syms)
        target_tradeable = max(0.0, 1.0 - locked_total)
        if tradeable_total > _WEIGHT_TOL:
            scale = min(1.0, target_tradeable / tradeable_total)
            for s in tradeable_syms:
                prev = working_weights[s]
                new_w = prev * scale
                if abs(prev - new_w) > 1e-12:
                    working_weights[s] = new_w
                    rule_adjustments.append(
                        RuleAdjustment(
                            symbol=s,
                            proposed_weight=prev,
                            accepted_weight=new_w,
                            rule_name="max_total_weight",
                            reason=(
                                f"Scaled {s} from {prev:.2%} to {new_w:.2%} to preserve "
                                "100% long-only capital limit."
                            ),
                        )
                    )

    # Rule 3: drawdown_trigger
    drawdown_triggered = drawdown >= config.drawdown_trigger - 1e-12
    if drawdown_triggered:
        # Block increasing exposure to any symbol (or opening new positions) during drawdown.
        for sym in eligible_symbols:
            prior_w = prior_weights_mtm.get(sym, 0.0)
            if working_weights[sym] > prior_w + _WEIGHT_TOL:
                prev = working_weights[sym]
                working_weights[sym] = prior_w
                rule_adjustments.append(
                    RuleAdjustment(
                        symbol=sym,
                        proposed_weight=prev,
                        accepted_weight=prior_w,
                        rule_name="drawdown_trigger",
                        reason=(
                            f"Drawdown {drawdown:.2%} >= {config.drawdown_trigger:.2%} trigger: "
                            f"blocked increasing {sym} above prior weight {prior_w:.2%}."
                        ),
                    )
                )

        max_equity_weight = max(0.0, 1.0 - config.drawdown_cash_floor)
        eq_total = sum(working_weights.values())
        if eq_total > max_equity_weight + 1e-12:
            locked_total = sum(
                working_weights[s] for s in eligible_symbols if s in locked_missing_symbols
            )
            tradeable_syms = [
                s
                for s in eligible_symbols
                if s not in locked_missing_symbols and working_weights[s] > _WEIGHT_TOL
            ]
            tradeable_total = sum(working_weights[s] for s in tradeable_syms)
            target_tradeable = max(0.0, max_equity_weight - locked_total)
            if tradeable_total > _WEIGHT_TOL:
                scale = min(1.0, target_tradeable / tradeable_total)
                for s in tradeable_syms:
                    prev = working_weights[s]
                    new_w = prev * scale
                    if abs(prev - new_w) > 1e-12:
                        working_weights[s] = new_w
                        rule_adjustments.append(
                            RuleAdjustment(
                                symbol=s,
                                proposed_weight=prev,
                                accepted_weight=new_w,
                                rule_name="drawdown_trigger",
                                reason=(
                                    f"Drawdown {drawdown:.2%} >= {config.drawdown_trigger:.2%} "
                                    f"trigger: scaled {s} from {prev:.2%} to {new_w:.2%} to "
                                    f"enforce {config.drawdown_cash_floor:.2%} cash floor."
                                ),
                            )
                        )
            if locked_total > max_equity_weight + _WEIGHT_TOL:
                valuation_notes.append(
                    f"Drawdown cash floor ({config.drawdown_cash_floor:.0%}) constrained by "
                    f"untradeable missing-quote holdings ({locked_total:.2%})."
                )

    # Convert accepted weights into whole share quantities (flooring prevents cap breaches).
    holdings_data: list[tuple[str, str, float, float | None, float, float, FreshnessStatus, datetime | None]] = []
    for sym in eligible_symbols:
        target_w = working_weights[sym]
        if sym in locked_missing_symbols:
            prior_h = prior_holdings_map[sym]
            price, freshness, ts = prior_prices[sym]
            shares = prior_h.shares
            avg_cost = prior_h.avg_cost
        elif target_w <= _WEIGHT_TOL or current_nav <= 0.0:
            continue
        else:
            q_price, q_freshness, q_ts = quotes[sym]
            price = float(q_price)
            freshness = q_freshness
            ts = q_ts
            prior_h = prior_holdings_map.get(sym)
            if prior_h is not None and abs(target_w - prior_weights_mtm.get(sym, 0.0)) <= _WEIGHT_TOL:
                shares = prior_h.shares
            else:
                shares = float(math.floor((target_w * current_nav) / price))

            if shares <= 0.0:
                continue

            if prior_h is None:
                avg_cost = price
            elif shares > prior_h.shares:
                prior_cost = prior_h.avg_cost if prior_h.avg_cost is not None else price
                avg_cost = (prior_h.shares * prior_cost + (shares - prior_h.shares) * price) / shares
            else:
                avg_cost = prior_h.avg_cost if prior_h.avg_cost is not None else price

        if shares <= 0.0:
            continue
        mv = round(shares * price, 6)
        holdings_data.append(
            (sym, assets[sym].sector, shares, avg_cost, price, mv, freshness, ts)
        )

    total_equity_mv = sum(item[5] for item in holdings_data)
    cash = max(0.0, round(current_nav - total_equity_mv, 6))
    final_nav = round(cash + total_equity_mv, 6)

    holdings: list[PortfolioHolding] = []
    for sym, sector, shares, avg_cost, price, mv, freshness, ts in holdings_data:
        weight = min(1.0, max(0.0, mv / final_nav)) if final_nav > 0.0 else 0.0
        holdings.append(
            PortfolioHolding(
                symbol=sym,
                sector=sector,
                shares=shares,
                avg_cost=avg_cost,
                price=price,
                market_value=mv,
                weight=weight,
                freshness_status=freshness,
                price_timestamp=ts,
            )
        )

    cash_weight = min(1.0, max(0.0, cash / final_nav)) if final_nav > 0.0 else 1.0

    # Conservation & long-only invariants
    total_weight = sum(h.weight for h in holdings) + cash_weight
    assert abs(total_weight - 1.0) <= 1e-6, f"Weights must sum to 1.0, got {total_weight}"
    assert all(h.weight >= 0.0 for h in holdings)
    assert cash_weight >= 0.0

    return PortfolioState(
        nav=final_nav,
        high_water_mark=round(max(high_water_mark, final_nav), 6),
        drawdown=drawdown,
        cash=cash,
        cash_weight=cash_weight,
        holdings=holdings,
        rule_adjustments=rule_adjustments,
        drawdown_triggered=drawdown_triggered,
        stale_symbols=stale_symbols,
        valuation_notes=valuation_notes,
        as_of=resolved_as_of,
    )
