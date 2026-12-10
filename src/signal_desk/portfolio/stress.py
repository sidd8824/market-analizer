"""Deterministic sector and symbol stress testing for paper portfolios."""

from __future__ import annotations

from typing import Optional

from signal_desk.models import (
    PortfolioConfig,
    PortfolioState,
    StressShock,
    StressTestResult,
)

_KNOWN_SECTOR_STRESS_DEFAULTS: dict[str, tuple[str, float, str]] = {
    "IT Services": (
        "IT Services -15% Shock",
        -0.15,
        "Global enterprise IT spending slowdown (-15% across IT Services).",
    ),
    "Financial Services": (
        "Financial Services -12% & RBI Tightening",
        -0.12,
        "Unexpected RBI rate hike and NIM compression (-12% Financial Services).",
    ),
}

DEFAULT_STRESS_SCENARIOS: tuple[StressShock, ...] = (
    StressShock(
        scenario_name=_KNOWN_SECTOR_STRESS_DEFAULTS["IT Services"][0],
        sector_shocks={"IT Services": _KNOWN_SECTOR_STRESS_DEFAULTS["IT Services"][1]},
        description=_KNOWN_SECTOR_STRESS_DEFAULTS["IT Services"][2],
    ),
    StressShock(
        scenario_name=_KNOWN_SECTOR_STRESS_DEFAULTS["Financial Services"][0],
        sector_shocks={"Financial Services": _KNOWN_SECTOR_STRESS_DEFAULTS["Financial Services"][1]},
        description=_KNOWN_SECTOR_STRESS_DEFAULTS["Financial Services"][2],
    ),
    StressShock(
        scenario_name="Broad Market -18% Risk-Off",
        sector_shocks={"IT Services": -0.18, "Financial Services": -0.18},
        description="Broad Indian equity market risk-off selloff (-18% across tracked sectors).",
    ),
)


def run_stress_test(
    portfolio: PortfolioState,
    shock: StressShock,
    config: PortfolioConfig,
) -> StressTestResult:
    """Evaluate a deterministic sector/symbol shock without mutating PortfolioState.

    Computes hypothetical stressed NAV, scenario return %, per-holding INR P&L
    contributions, post-stress drawdown against observed ``high_water_mark``, and
    which ``PortfolioConfig`` risk triggers would fire. Observed portfolio NAV and
    realized drawdown remain strictly untouched.
    """
    starting_nav = float(portfolio.nav)
    holding_contributions: dict[str, float] = {}
    stressed_equity_total = 0.0

    for holding in portfolio.holdings:
        raw_shock = shock.symbol_shocks.get(
            holding.symbol,
            shock.sector_shocks.get(holding.sector, 0.0),
        )
        effective_shock = max(-1.0, float(raw_shock))
        pnl_inr = holding.market_value * effective_shock
        stressed_mv = max(0.0, holding.market_value + pnl_inr)
        holding_contributions[holding.symbol] = round(pnl_inr, 2)
        stressed_equity_total += stressed_mv

    stressed_nav = round(float(portfolio.cash) + stressed_equity_total, 2)
    scenario_return_pct = (
        round(((stressed_nav - starting_nav) / starting_nav) * 100.0, 4)
        if starting_nav > 0.0
        else 0.0
    )

    hwm = max(float(portfolio.high_water_mark), starting_nav)
    post_stress_drawdown = (
        round(max(0.0, min(1.0, (hwm - stressed_nav) / hwm)), 6)
        if hwm > 0.0
        else 0.0
    )

    triggers_hit: list[str] = []
    if post_stress_drawdown >= config.drawdown_trigger - 1e-12:
        triggers_hit.append("drawdown_trigger")
        stressed_cash_weight = (float(portfolio.cash) / stressed_nav) if stressed_nav > 0.0 else 1.0
        if stressed_cash_weight < config.drawdown_cash_floor - 1e-12:
            triggers_hit.append("drawdown_cash_floor")

    return StressTestResult(
        scenario_name=shock.scenario_name,
        sector_shocks=dict(shock.sector_shocks),
        symbol_shocks=dict(shock.symbol_shocks),
        starting_nav=starting_nav,
        stressed_nav=stressed_nav,
        scenario_return_pct=scenario_return_pct,
        holding_contributions=holding_contributions,
        triggers_hit=triggers_hit,
        post_stress_drawdown=post_stress_drawdown,
    )


def compute_holding_stress_breakdown(
    portfolio: PortfolioState,
    result: StressTestResult,
) -> dict[str, dict[str, float]]:
    """Return per-holding INR and percentage stress contributions for display/reporting."""
    breakdown: dict[str, dict[str, float]] = {}
    starting_nav = float(result.starting_nav)
    holdings_by_sym = {h.symbol: h for h in portfolio.holdings}

    for sym, inr_impact in result.holding_contributions.items():
        holding = holdings_by_sym.get(sym)
        holding_mv = holding.market_value if holding is not None else 0.0
        pct_of_nav = round((inr_impact / starting_nav) * 100.0, 4) if starting_nav > 0.0 else 0.0
        holding_return_pct = (
            round((inr_impact / holding_mv) * 100.0, 4) if holding_mv > 0.0 else 0.0
        )
        breakdown[sym] = {
            "inr_impact": round(inr_impact, 2),
            "pct_of_nav": pct_of_nav,
            "holding_return_pct": holding_return_pct,
        }
    return breakdown


def run_default_stress_suite(
    portfolio: PortfolioState,
    config: PortfolioConfig,
    *,
    watchlist_sectors: Optional[list[str]] = None,
) -> list[StressTestResult]:
    """Run dynamic per-sector and broad risk-off stress tests for the active portfolio/watchlist."""
    observed_sectors: list[str] = []
    for sec in watchlist_sectors or []:
        if sec not in observed_sectors:
            observed_sectors.append(sec)
    for h in portfolio.holdings:
        if h.sector not in observed_sectors:
            observed_sectors.append(h.sector)
    if not observed_sectors:
        observed_sectors = ["IT Services", "Financial Services"]

    scenarios: list[StressShock] = []
    for sector in observed_sectors:
        if sector in _KNOWN_SECTOR_STRESS_DEFAULTS:
            name, mag, desc = _KNOWN_SECTOR_STRESS_DEFAULTS[sector]
        else:
            name = f"{sector} -15% Shock"
            mag = -0.15
            desc = f"Sector downturn shock (-15% across {sector})."
        scenarios.append(
            StressShock(
                scenario_name=name,
                sector_shocks={sector: mag},
                description=desc,
            )
        )

    broad_sectors = {sector: -0.18 for sector in observed_sectors}
    scenarios.append(
        StressShock(
            scenario_name="Broad Market -18% Risk-Off",
            sector_shocks=broad_sectors,
            description="Broad Indian equity market risk-off selloff (-18% across tracked sectors).",
        )
    )
    return [run_stress_test(portfolio, scenario, config) for scenario in scenarios]
