"""Deterministic unit tests for paper portfolio simulator and stress testing."""

from __future__ import annotations

from datetime import date, datetime, timezone

import pytest

from signal_desk.config import DEFAULT_WATCHLIST
from signal_desk.models import (
    AssetSpec,
    ForecastRecord,
    FreshnessStatus,
    PortfolioConfig,
    PortfolioState,
    StressShock,
)
from signal_desk.portfolio import (
    compute_holding_stress_breakdown,
    propose_weights_from_forecasts,
    rebalance_portfolio,
    run_default_stress_suite,
    run_stress_test,
)

_AS_OF = datetime(2026, 12, 10, 10, 0, tzinfo=timezone.utc)


def _equity_assets() -> dict[str, AssetSpec]:
    return {a.symbol: a for a in DEFAULT_WATCHLIST.equities}


def _make_forecast(
    symbol: str,
    probability: float | None,
    *,
    abstained: bool = False,
    version: int = 1,
) -> ForecastRecord:
    return ForecastRecord(
        forecast_id=f"fc-{symbol.lower()}-v{version}",
        analysis_id="run-test-001",
        version=version,
        symbol=symbol,
        issued_at=_AS_OF,
        start_session=date(2026, 12, 10),
        end_session=date(2027, 1, 8),
        snapshot_id="snap-test-001",
        probability=probability,
        abstained=abstained,
        abstention_reason="Insufficient verified evidence." if abstained else None,
        evidence_ids=["ev-1"] if not abstained else [],
        rationale="Deterministic test forecast.",
        baseline_probability=0.50,
    )


def test_propose_weights_from_forecasts_rules_and_version_dedup() -> None:
    cfg = PortfolioConfig()
    forecasts = [
        _make_forecast("TCS", 0.60, version=1),
        _make_forecast("TCS", 0.70, version=2),  # latest -> raw 0.40
        _make_forecast("INFY", 0.50),  # <= 0.50 -> 0.0
        _make_forecast("HDFCBANK", None, abstained=True),  # abstained -> 0.0
    ]
    weights = propose_weights_from_forecasts(forecasts, cfg)
    assert set(weights.keys()) == {"TCS", "INFY", "HDFCBANK"}
    assert weights["TCS"] == pytest.approx(0.40)  # raw before 25% cap
    assert weights["INFY"] == 0.0
    assert weights["HDFCBANK"] == 0.0

    # Normalization when sum of strong convictions exceeds 1.0
    strong_forecasts = [
        _make_forecast("TCS", 0.85),  # 0.70
        _make_forecast("INFY", 0.85),  # 0.70
        _make_forecast("HDFCBANK", 0.80),  # 0.60 -> sum 2.00
    ]
    norm_weights = propose_weights_from_forecasts(strong_forecasts, cfg)
    assert sum(norm_weights.values()) == pytest.approx(1.0)
    assert norm_weights["TCS"] == pytest.approx(0.35)
    assert norm_weights["HDFCBANK"] == pytest.approx(0.30)


def test_rebalance_weight_conservation_and_whole_share_rounding() -> None:
    cfg = PortfolioConfig()
    assets = _equity_assets()
    quotes = {
        "TCS": (2676.2, FreshnessStatus.FRESH, _AS_OF),
        "INFY": (1227.2, FreshnessStatus.DELAYED, _AS_OF),
        "HDFCBANK": (863.05, FreshnessStatus.FRESH, _AS_OF),
    }
    state = rebalance_portfolio(
        proposed_weights={"TCS": 0.20, "INFY": 0.15, "HDFCBANK": 0.25},
        assets=assets,
        quotes=quotes,
        config=cfg,
        as_of=_AS_OF,
    )

    assert state.nav == pytest.approx(1_000_000.0)
    assert state.cash >= 0.0
    assert state.cash_weight >= 0.0
    assert all(h.weight >= 0.0 for h in state.holdings)
    assert all(h.shares.is_integer() for h in state.holdings)
    assert sum(h.weight for h in state.holdings) + state.cash_weight == pytest.approx(1.0, abs=1e-6)
    assert state.rule_adjustments == []
    assert state.stale_symbols == []

    # Verify individual holdings stayed <= target due to whole-share flooring
    by_sym = {h.symbol: h for h in state.holdings}
    assert by_sym["TCS"].shares == 74.0  # floor(200_000 / 2676.2)
    assert by_sym["TCS"].weight <= 0.20
    assert by_sym["HDFCBANK"].weight <= 0.25


def test_rebalance_position_cap_and_it_sector_cap() -> None:
    cfg = PortfolioConfig()
    assets = _equity_assets()
    # Exact-divisible prices so weight boundaries are crisp
    quotes = {
        "TCS": (2500.0, FreshnessStatus.FRESH, _AS_OF),
        "INFY": (1000.0, FreshnessStatus.FRESH, _AS_OF),
        "HDFCBANK": (1000.0, FreshnessStatus.FRESH, _AS_OF),
    }

    # Boundary check: TCS=0.20, INFY=0.20 (40% IT Services), HDFCBANK=0.25 -> no adjustments
    boundary_state = rebalance_portfolio(
        proposed_weights={"TCS": 0.20, "INFY": 0.20, "HDFCBANK": 0.25},
        assets=assets,
        quotes=quotes,
        config=cfg,
        as_of=_AS_OF,
    )
    assert boundary_state.rule_adjustments == []
    b_map = {h.symbol: h for h in boundary_state.holdings}
    assert b_map["TCS"].weight == pytest.approx(0.20)
    assert b_map["INFY"].weight == pytest.approx(0.20)
    assert b_map["HDFCBANK"].weight == pytest.approx(0.25)

    # Breach both 25% position cap (TCS=0.35, INFY=0.30, HDFCBANK=0.30) and 40% IT sector cap
    capped_state = rebalance_portfolio(
        proposed_weights={"TCS": 0.35, "INFY": 0.30, "HDFCBANK": 0.30},
        assets=assets,
        quotes=quotes,
        config=cfg,
        as_of=_AS_OF,
    )
    c_map = {h.symbol: h for h in capped_state.holdings}
    assert c_map["TCS"].weight == pytest.approx(0.20)
    assert c_map["INFY"].weight == pytest.approx(0.20)
    assert c_map["TCS"].weight + c_map["INFY"].weight <= 0.40 + 1e-9
    assert c_map["HDFCBANK"].weight == pytest.approx(0.25)
    assert capped_state.cash_weight == pytest.approx(0.35)

    rules = [(adj.symbol, adj.rule_name, round(adj.accepted_weight, 4)) for adj in capped_state.rule_adjustments]
    assert ("TCS", "max_position_weight", 0.25) in rules
    assert ("INFY", "max_position_weight", 0.25) in rules
    assert ("HDFCBANK", "max_position_weight", 0.25) in rules
    assert ("TCS", "max_sector_weight", 0.20) in rules
    assert ("INFY", "max_sector_weight", 0.20) in rules


def test_stale_and_missing_quote_handling() -> None:
    cfg = PortfolioConfig()
    assets = _equity_assets()
    initial_quotes = {
        "TCS": (2500.0, FreshnessStatus.FRESH, _AS_OF),
        "INFY": (1000.0, FreshnessStatus.FRESH, _AS_OF),
        "HDFCBANK": (1000.0, FreshnessStatus.FRESH, _AS_OF),
    }
    prior = rebalance_portfolio(
        proposed_weights={"TCS": 0.15, "HDFCBANK": 0.10},
        assets=assets,
        quotes=initial_quotes,
        config=cfg,
        as_of=_AS_OF,
    )

    # Next rebalance:
    # - TCS has STALE quote (still valued at 2500, but increase 0.15 -> 0.25 is blocked!)
    # - HDFCBANK quote is MISSING (held at prior price 1000 flagged STALE, rebalance blocked!)
    # - INFY has STALE quote and no prior holding (new buy 0.15 -> 0.0 blocked!)
    next_quotes = {
        "TCS": (2500.0, FreshnessStatus.STALE, _AS_OF),
        "INFY": (1000.0, FreshnessStatus.STALE, _AS_OF),
    }
    updated = rebalance_portfolio(
        proposed_weights={"TCS": 0.25, "INFY": 0.15, "HDFCBANK": 0.20},
        assets=assets,
        quotes=next_quotes,
        config=cfg,
        prior_state=prior,
        as_of=_AS_OF,
    )

    assert set(updated.stale_symbols) == {"TCS", "INFY", "HDFCBANK"}
    assert len(updated.valuation_notes) >= 3
    u_map = {h.symbol: h for h in updated.holdings}
    assert u_map["TCS"].weight == pytest.approx(0.15)
    assert u_map["HDFCBANK"].weight == pytest.approx(0.10)
    assert u_map["HDFCBANK"].freshness_status == FreshnessStatus.STALE
    assert "INFY" not in u_map

    rule_map = {(a.symbol, a.rule_name): a for a in updated.rule_adjustments}
    assert ("TCS", "stale_quote_block") in rule_map
    assert ("INFY", "stale_quote_block") in rule_map
    assert ("HDFCBANK", "missing_quote_hold") in rule_map


def test_overnight_gap_drawdown_trigger_enforces_50pct_cash_and_blocks_buys() -> None:
    cfg = PortfolioConfig()
    assets = _equity_assets()
    day1_quotes = {
        "TCS": (2500.0, FreshnessStatus.FRESH, _AS_OF),
        "INFY": (1000.0, FreshnessStatus.FRESH, _AS_OF),
        "HDFCBANK": (1000.0, FreshnessStatus.FRESH, _AS_OF),
    }
    # Start with 65% equity (TCS 20%, INFY 20%, HDFCBANK 25%) and 35% cash
    day1 = rebalance_portfolio(
        proposed_weights={"TCS": 0.20, "INFY": 0.20, "HDFCBANK": 0.25},
        assets=assets,
        quotes=day1_quotes,
        config=cfg,
        as_of=_AS_OF,
    )
    assert day1.nav == pytest.approx(1_000_000.0)
    assert day1.drawdown_triggered is False

    # Overnight gap down: TCS -20% (2000), INFY -20% (800), HDFCBANK -16% (840)
    # Equity MTM: 80*2000 + 200*800 + 250*840 = 160k + 160k + 210k = 530k
    # NAV = 350k cash + 530k equity = 880k -> drawdown = 12% >= 10%
    day2_quotes = {
        "TCS": (2000.0, FreshnessStatus.FRESH, _AS_OF),
        "INFY": (800.0, FreshnessStatus.FRESH, _AS_OF),
        "HDFCBANK": (840.0, FreshnessStatus.FRESH, _AS_OF),
    }
    day2 = rebalance_portfolio(
        proposed_weights={"TCS": 0.25, "INFY": 0.25, "HDFCBANK": 0.25},
        assets=assets,
        quotes=day2_quotes,
        config=cfg,
        prior_state=day1,
        as_of=_AS_OF,
    )

    assert day2.high_water_mark == pytest.approx(1_000_000.0)
    assert day2.nav == pytest.approx(880_000.0)
    assert day2.drawdown == pytest.approx(0.12)
    assert day2.drawdown_triggered is True
    assert day2.cash_weight >= cfg.drawdown_cash_floor - 1e-9
    assert sum(h.weight for h in day2.holdings) <= 0.50 + 1e-9
    assert any(adj.rule_name == "drawdown_trigger" for adj in day2.rule_adjustments)

    # Exact 10% drawdown boundary when cash-rich also blocks new equity buy
    cash_heavy = rebalance_portfolio(
        proposed_weights={"TCS": 0.25},
        assets=assets,
        quotes={"TCS": (2500.0, FreshnessStatus.FRESH, _AS_OF), "INFY": (1000.0, FreshnessStatus.FRESH, _AS_OF)},
        config=cfg,
        as_of=_AS_OF,
    )
    # TCS drops 40% to 1500 -> NAV drops from 1,000,000 to 900,000 (exact 10% drawdown)
    boundary_dd = rebalance_portfolio(
        proposed_weights={"TCS": 0.25, "INFY": 0.20},
        assets=assets,
        quotes={"TCS": (1500.0, FreshnessStatus.FRESH, _AS_OF), "INFY": (1000.0, FreshnessStatus.FRESH, _AS_OF)},
        config=cfg,
        prior_state=cash_heavy,
        as_of=_AS_OF,
    )
    assert boundary_dd.drawdown == pytest.approx(0.10)
    assert boundary_dd.drawdown_triggered is True
    # INFY had 0 prior weight -> blocked from being bought during active drawdown!
    assert all(h.symbol != "INFY" for h in boundary_dd.holdings)


def test_stress_suite_and_separation_from_observed_portfolio() -> None:
    cfg = PortfolioConfig()
    assets = _equity_assets()
    quotes = {
        "TCS": (2500.0, FreshnessStatus.FRESH, _AS_OF),
        "INFY": (1000.0, FreshnessStatus.FRESH, _AS_OF),
        "HDFCBANK": (1000.0, FreshnessStatus.FRESH, _AS_OF),
    }
    portfolio: PortfolioState = rebalance_portfolio(
        proposed_weights={"TCS": 0.20, "INFY": 0.20, "HDFCBANK": 0.25},
        assets=assets,
        quotes=quotes,
        config=cfg,
        as_of=_AS_OF,
    )
    snapshot_before = portfolio.model_copy(deep=True)

    results = run_default_stress_suite(portfolio, cfg)
    assert len(results) == 3
    names = [r.scenario_name for r in results]
    assert "IT Services -15% Shock" in names
    assert "Financial Services -12% & RBI Tightening" in names
    assert "Broad Market -18% Risk-Off" in names

    it_shock = results[0]
    # 400k in IT Services * -15% = -60k -> stressed NAV 940k (-6.0%) -> <10% trigger
    assert it_shock.starting_nav == pytest.approx(1_000_000.0)
    assert it_shock.stressed_nav == pytest.approx(940_000.0)
    assert it_shock.scenario_return_pct == pytest.approx(-6.0)
    assert it_shock.holding_contributions["TCS"] == pytest.approx(-30_000.0)
    assert it_shock.holding_contributions["INFY"] == pytest.approx(-30_000.0)
    assert it_shock.holding_contributions["HDFCBANK"] == pytest.approx(0.0)
    assert it_shock.post_stress_drawdown == pytest.approx(0.06)
    assert it_shock.triggers_hit == []

    breakdown = compute_holding_stress_breakdown(portfolio, it_shock)
    assert breakdown["TCS"]["inr_impact"] == pytest.approx(-30_000.0)
    assert breakdown["TCS"]["pct_of_nav"] == pytest.approx(-3.0)
    assert breakdown["TCS"]["holding_return_pct"] == pytest.approx(-15.0)

    broad_shock = results[2]
    # 650k equity * -18% = -117k -> stressed NAV 883k (-11.7%) -> triggers drawdown & cash floor!
    assert broad_shock.stressed_nav == pytest.approx(883_000.0)
    assert broad_shock.post_stress_drawdown == pytest.approx(0.117)
    assert "drawdown_trigger" in broad_shock.triggers_hit
    assert "drawdown_cash_floor" in broad_shock.triggers_hit

    # Custom symbol shock override
    custom = run_stress_test(
        portfolio,
        StressShock(
            scenario_name="TCS Single-Name -25% Shock",
            sector_shocks={"IT Services": -0.05},
            symbol_shocks={"TCS": -0.25},
        ),
        cfg,
    )
    assert custom.holding_contributions["TCS"] == pytest.approx(-50_000.0)
    assert custom.holding_contributions["INFY"] == pytest.approx(-10_000.0)

    # Observed PortfolioState must remain strictly untouched by stress tests
    assert portfolio == snapshot_before
    assert portfolio.nav == 1_000_000.0
    assert portfolio.drawdown == 0.0
    assert portfolio.drawdown_triggered is False
