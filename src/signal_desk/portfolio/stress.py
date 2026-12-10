"""Deterministic sector and symbol stress testing for paper portfolios."""

from __future__ import annotations

from signal_desk.models import (
    PortfolioConfig,
    PortfolioState,
    StressShock,
    StressTestResult,
)

DEFAULT_STRESS_SCENARIOS: tuple[StressShock, ...] = (
    StressShock(
        scenario_name="IT Services -15% Shock",
        sector_shocks={"IT Services": -0.15},
        description="Global enterprise IT spending slowdown (-15% across IT Services).",
    ),
    StressShock(
        scenario_name="Financial Services -12% & RBI Tightening",
        sector_shocks={"Financial Services": -0.12},
        description="Unexpected RBI rate hike and NIM compression (-12% Financial Services).",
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
) -> list[StressTestResult]:
    """Run the default Indian equity & macro stress suite on a portfolio snapshot."""
    observed_sectors = {h.sector for h in portfolio.holdings}
    broad_sectors = {"IT Services": -0.18, "Financial Services": -0.18}
    for sector in sorted(observed_sectors):
        broad_sectors.setdefault(sector, -0.18)

    scenarios = [
        DEFAULT_STRESS_SCENARIOS[0],
        DEFAULT_STRESS_SCENARIOS[1],
        StressShock(
            scenario_name=DEFAULT_STRESS_SCENARIOS[2].scenario_name,
            sector_shocks=broad_sectors,
            description=DEFAULT_STRESS_SCENARIOS[2].description,
        ),
    ]
    return [run_stress_test(portfolio, scenario, config) for scenario in scenarios]
