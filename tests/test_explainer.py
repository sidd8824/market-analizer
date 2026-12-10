"""Unit tests for English and Hindi beginner-facing explanations."""

from __future__ import annotations

from datetime import date, datetime, timezone

import pytest

from signal_desk.config import DEFAULT_WATCHLIST
from signal_desk.explain import build_beginner_explanation
from signal_desk.models import (
    ForecastRecord,
    FreshnessStatus,
    JudgeSynthesis,
    PortfolioConfig,
    RunMode,
)
from signal_desk.portfolio import rebalance_portfolio, run_default_stress_suite

_AS_OF = datetime(2026, 12, 10, 10, 0, tzinfo=timezone.utc)

_REQUIRED_KEYS = {
    "headline",
    "thesis_plain",
    "why_prob_is_what_it_is",
    "top_risk_plain",
    "portfolio_rule_plain",
    "uncertainty_and_disclaimer",
    "citation_footer",
}


def _sample_inputs() -> tuple:
    tcs = DEFAULT_WATCHLIST.get_asset("TCS")
    assert tcs is not None

    synthesis = JudgeSynthesis(
        symbol="TCS",
        strongest_bull="Q2 FY27 consolidated revenue reached 73188 INR crore with 38.37 INR EPS (ev-tcs-q2).",
        strongest_bear="RBI hiked repo rate +50 bps to 6.00% on Dec 04, 2026 (ev-rbi-1638), keeping valuations sensitive.",
        resolved_disagreements=["Dividend of 12.00 INR/share confirmed in audited Q2 filing."],
        open_uncertainties=["North America BFSI discretionary deal conversion pace in Q3."],
        change_triggers=["Book-to-bill drops below 1.0x or CPI rises above 6.5%."],
        plain_language_thesis="Steady IT services leader with 73188 INR crore Q2 revenue and 13934 INR crore PAT.",
        top_risk="Global IT budget delays combined with 6.00% RBI repo rate tightening.",
        evidence_ids=["ev-tcs-q2", "ev-rbi-1638"],
    )

    forecast = ForecastRecord(
        forecast_id="fc-tcs-001",
        analysis_id="run-001",
        version=1,
        symbol="TCS",
        issued_at=_AS_OF,
        start_session=date(2026, 12, 10),
        end_session=date(2027, 1, 8),
        snapshot_id="snap-2026-12-10",
        mode=RunMode.FIXTURE,
        probability=0.62,
        baseline_probability=0.51,
        evidence_ids=["ev-tcs-q2", "ev-tcs-nse-dec09"],
        rationale="Audited Q2 revenue 73188 INR crore supports mild 62.0% outperformance odds.",
    )

    cfg = PortfolioConfig()
    assets = {a.symbol: a for a in DEFAULT_WATCHLIST.equities}
    quotes = {
        "TCS": (2500.0, FreshnessStatus.FRESH, _AS_OF),
        "INFY": (1000.0, FreshnessStatus.FRESH, _AS_OF),
        "HDFCBANK": (1000.0, FreshnessStatus.FRESH, _AS_OF),
    }
    portfolio = rebalance_portfolio(
        proposed_weights={"TCS": 0.30, "INFY": 0.10, "HDFCBANK": 0.20},
        assets=assets,
        quotes=quotes,
        config=cfg,
        as_of=_AS_OF,
    )
    stress_results = run_default_stress_suite(portfolio, cfg)
    return tcs, synthesis, forecast, portfolio, stress_results


def test_explainer_english_and_hindi_preserve_numbers_and_evidence_ids() -> None:
    tcs, synthesis, forecast, portfolio, stress_results = _sample_inputs()

    en = build_beginner_explanation(
        tcs,
        synthesis,
        forecast,
        portfolio=portfolio,
        stress_results=stress_results,
        language="en",
    )
    hi = build_beginner_explanation(
        tcs,
        synthesis,
        forecast,
        portfolio=portfolio,
        stress_results=stress_results,
        language="hi",
    )

    assert set(en.keys()) == _REQUIRED_KEYS
    assert set(hi.keys()) == _REQUIRED_KEYS
    assert all(isinstance(v, str) and v.strip() for v in en.values())
    assert all(isinstance(v, str) and v.strip() for v in hi.values())

    # Verify Hindi script & distinct localized framing
    hi_joined = "\n".join(hi.values())
    en_joined = "\n".join(en.values())
    assert any("\u0900" <= ch <= "\u097f" for ch in hi_joined)
    assert "निवेश सलाह नहीं" in hi["uncertainty_and_disclaimer"]
    assert "NOT SEBI-registered investment advice" in en["uncertainty_and_disclaimer"]

    # Every evidence_id, forecast/snapshot ID, and exact numerical value must be preserved verbatim
    expected_tokens = [
        "ev-tcs-q2",
        "ev-tcs-nse-dec09",
        "ev-rbi-1638",
        "fc-tcs-001",
        "snap-2026-12-10",
        "20",
        "62.0%",
        "0.62",
        "51.0%",
        "0.51",
        "73188",
        "13934",
        "38.37",
        "6.00%",
        "12.00",
        "1,000,000.00",
        "2,500.00",
        "25.00%",
        "30.00%",
        "max_position_weight",
        "IT Services -15% Shock",
        "-37,500.00",
        "947,500.00",
    ]
    for token in expected_tokens:
        assert token in en_joined, f"Missing {token!r} in English explanation"
        assert token in hi_joined, f"Missing {token!r} in Hindi explanation"


def test_explainer_abstained_forecast_and_optional_inputs() -> None:
    tcs = DEFAULT_WATCHLIST.get_asset("TCS")
    assert tcs is not None

    synthesis = JudgeSynthesis(
        symbol="TCS",
        strongest_bull="No verified bullish filing within 90 days.",
        strongest_bear="Missing fresh primary-source quarterly results.",
        plain_language_thesis="Insufficient fresh verified evidence to form an investment view.",
        top_risk="Data staleness prevents reliable risk evaluation.",
        open_uncertainties=["Missing latest quarterly numbers."],
        evidence_ids=[],
    )
    abstained_fc = ForecastRecord(
        forecast_id="fc-tcs-abs",
        analysis_id="run-002",
        symbol="TCS",
        issued_at=_AS_OF,
        start_session=date(2026, 12, 10),
        snapshot_id="snap-stale",
        abstained=True,
        abstention_reason="Fewer than 2 verified evidence records available.",
        evidence_ids=[],
        rationale="Abstained due to insufficient verified evidence.",
    )

    en = build_beginner_explanation(tcs, synthesis, abstained_fc, language="en")
    hi = build_beginner_explanation(tcs, synthesis, abstained_fc, language="hi")

    assert "Abstained" in en["headline"]
    assert "Fewer than 2 verified evidence records available." in en["why_prob_is_what_it_is"]
    assert "none" in en["citation_footer"]

    assert "रोका गया (Abstained)" in hi["headline"]
    assert "Fewer than 2 verified evidence records available." in hi["why_prob_is_what_it_is"]
    assert "none" in hi["citation_footer"]


def test_explainer_drawdown_and_stale_alerts() -> None:
    tcs, synthesis, forecast, portfolio, _ = _sample_inputs()
    stressed_portfolio = portfolio.model_copy(
        update={
            "drawdown": 0.12,
            "drawdown_triggered": True,
            "stale_symbols": ["TCS"],
        }
    )

    en = build_beginner_explanation(tcs, synthesis, forecast, portfolio=stressed_portfolio, language="en")
    hi = build_beginner_explanation(tcs, synthesis, forecast, portfolio=stressed_portfolio, language="hi")

    assert "drawdown_triggered=True" in en["portfolio_rule_plain"]
    assert "stale/missing" in en["portfolio_rule_plain"]
    assert "12.00%" in en["portfolio_rule_plain"]

    assert "drawdown_triggered=True" in hi["portfolio_rule_plain"]
    assert "stale" in hi["portfolio_rule_plain"]
    assert "12.00%" in hi["portfolio_rule_plain"]


def test_explainer_rejects_unsupported_language() -> None:
    tcs, synthesis, forecast, _, _ = _sample_inputs()
    with pytest.raises(ValueError, match="Unsupported language"):
        build_beginner_explanation(tcs, synthesis, forecast, language="fr")  # type: ignore[arg-type]
