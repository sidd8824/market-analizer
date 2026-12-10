"""Unit tests for core Pydantic v2 models and desk configuration."""

from __future__ import annotations

from datetime import date, datetime, timezone

import pytest
from pydantic import ValidationError

from signal_desk.config import (
    BENCHMARK_SYMBOL,
    DEFAULT_PORTFOLIO_CONFIG,
    DEFAULT_WATCHLIST,
    DeskSettings,
)
from signal_desk.models import (
    AccountingBasis,
    AgentBrief,
    AgentRole,
    AnalysisBundle,
    AssetSpec,
    CitationRef,
    EvaluationStatus,
    EvaluationSummary,
    EvidenceLocator,
    EvidenceRecord,
    FactItem,
    ForecastRecord,
    FreshnessStatus,
    JudgeSynthesis,
    MarketShockInput,
    PortfolioConfig,
    PortfolioHolding,
    PortfolioState,
    Rebuttal,
    ResolvedForecast,
    RuleAdjustment,
    RunMetadata,
    RunMode,
    ShockClassification,
    ShockComparison,
    SourceType,
    StressShock,
    StressTestResult,
    VerificationStatus,
    WatchlistConfig,
)


def test_default_watchlist_structure_and_lookup() -> None:
    assert DEFAULT_WATCHLIST.symbols == ["TCS", "INFY", "HDFCBANK"]
    assert DEFAULT_WATCHLIST.benchmark.symbol == BENCHMARK_SYMBOL
    assert DEFAULT_WATCHLIST.benchmark.is_benchmark is True
    assert {a.sector for a in DEFAULT_WATCHLIST.equities} == {
        "IT Services",
        "Financial Services",
    }
    assert DEFAULT_WATCHLIST.get_asset("TCS.NS") is not None
    assert DEFAULT_WATCHLIST.get_asset("hdfcbank") is not None
    assert DEFAULT_WATCHLIST.get_asset("^NSEI") is not None


def test_watchlist_requires_two_sectors() -> None:
    single_sector_equities = [
        AssetSpec(symbol="TCS", name="TCS", sector="IT Services", market_ticker="TCS.NS"),
        AssetSpec(symbol="INFY", name="Infosys", sector="IT Services", market_ticker="INFY.NS"),
    ]
    benchmark = AssetSpec(
        symbol="^NSEI",
        name="NIFTY 50",
        sector="Benchmark",
        market_ticker="^NSEI",
        is_benchmark=True,
    )
    with pytest.raises(ValidationError, match="at least 2 distinct sectors"):
        WatchlistConfig(equities=single_sector_equities, benchmark=benchmark)


def test_evidence_record_and_fact_item_unknown_preservation() -> None:
    ev = EvidenceRecord(
        evidence_id="ev-rbi-2026-10",
        publisher="Reserve Bank of India",
        source_type=SourceType.MACRO_RELEASE,
        scope="MACRO_IN",
        canonical_url="https://www.rbi.org.in/scripts/bs_pressreleasedisplay.aspx?prid=64116",
        published_at="unknown",
        locator="Page 1, Para 2",
        excerpt="MPC decided to keep the policy repo rate unchanged.",
        verification_status=VerificationStatus.VERIFIED,
        freshness_status=FreshnessStatus.FRESH,
        reason_codes=["OFFICIAL_DOMAIN_RBI"],
    )
    assert ev.published_at is None
    assert ev.symbol is None
    assert ev.scope == "MACRO_IN"
    assert isinstance(ev.locator, EvidenceLocator)
    assert ev.locator.section == "Page 1, Para 2"

    fact = FactItem(
        symbol="TCS",
        period="Q2 FY27",
        currency="INR",
        units="crore",
        basis=AccountingBasis.CONSOLIDATED,
        metric="revenue",
        value="N/A",
        evidence_id=ev.evidence_id,
    )
    assert fact.value is None

    with pytest.raises(ValidationError, match="symbol.*scope"):
        EvidenceRecord(
            evidence_id="ev-missing-scope",
            publisher="NSE",
            source_type=SourceType.FILING,
            canonical_url="https://www.nseindia.com/example",
            excerpt="Missing both symbol and scope.",
            verification_status=VerificationStatus.VERIFIED,
        )


def test_forecast_record_abstention_invariants() -> None:
    base_kwargs = dict(
        forecast_id="fc-tcs-001",
        analysis_id="run-001",
        symbol="TCS",
        start_session=date(2026, 12, 10),
        end_session=date(2027, 1, 8),
        snapshot_id="snap-001",
        rationale="Grounded in verified filing and RBI MPC snapshot.",
        evidence_ids=["ev-1"],
    )

    valid_fc = ForecastRecord(probability=0.62, baseline_probability=0.51, **base_kwargs)
    assert valid_fc.probability == 0.62
    assert valid_fc.horizon_sessions == 20

    abstained_fc = ForecastRecord(
        abstained=True,
        abstention_reason="Stale filing evidence (>90 days) for symbol.",
        **base_kwargs,
    )
    assert abstained_fc.probability is None

    with pytest.raises(ValidationError, match="probability=None"):
        ForecastRecord(
            abstained=True,
            abstention_reason="Insufficient verified evidence.",
            probability=0.55,
            **base_kwargs,
        )

    with pytest.raises(ValidationError, match="abstention_reason"):
        ForecastRecord(abstained=True, **base_kwargs)

    with pytest.raises(ValidationError, match="non-abstained forecasts must provide a probability"):
        ForecastRecord(abstained=False, **base_kwargs)


def test_shock_comparison_unchanged_invariant() -> None:
    shock_in = MarketShockInput(
        headline_or_text="Unverified social post claims sudden TCS CFO exit",
        source_url="https://example-rumor.invalid/post/1",
        symbol="TCS",
        is_preset=True,
        preset_id="preset_unverified_rumor",
    )
    assert shock_in.symbol == "TCS"

    accepted = ShockComparison(
        analysis_id="run-001",
        frozen_snapshot_id="snap-001",
        shock_item_id="shock-1",
        classification=ShockClassification.QUARANTINED,
        reason="Unverified domain; failed primary-source trust gate.",
        evidence_used=[],
        before_forecast_id="fc-tcs-001",
        after_forecast_id="fc-tcs-001",
        before_prob=0.62,
        after_prob=0.62,
        delta_pp=0.0,
        before_thesis="Steady margin outlook supported by Q2 filing.",
        after_thesis="Steady margin outlook supported by Q2 filing.",
        portfolio_impact_summary="No portfolio change; quarantined shock ignored.",
        unchanged_enforced=True,
    )
    assert accepted.unchanged_enforced is True

    with pytest.raises(ValidationError, match="leave probability unchanged"):
        ShockComparison(
            analysis_id="run-001",
            frozen_snapshot_id="snap-001",
            shock_item_id="shock-2",
            classification=ShockClassification.PENDING_VERIFICATION,
            reason="Awaiting NSE exchange confirmation.",
            before_forecast_id="fc-tcs-001",
            after_forecast_id="fc-tcs-002",
            before_prob=0.62,
            after_prob=0.45,
            delta_pp=-17.0,
            before_thesis="Original thesis.",
            after_thesis="Original thesis.",
            portfolio_impact_summary="Invalid move.",
            unchanged_enforced=True,
        )


def test_portfolio_config_defaults_and_analysis_bundle_round_trip() -> None:
    cfg = PortfolioConfig()
    assert cfg == DEFAULT_PORTFOLIO_CONFIG
    assert cfg.starting_cash == 1_000_000.0
    assert cfg.max_position_weight == 0.25
    assert cfg.max_sector_weight == 0.40
    assert cfg.drawdown_trigger == 0.10
    assert cfg.drawdown_cash_floor == 0.50

    now = datetime(2026, 12, 10, 5, 30, tzinfo=timezone.utc)
    ev = EvidenceRecord(
        evidence_id="ev-tcs-q2",
        publisher="NSE India",
        source_type=SourceType.FILING,
        symbol="TCS",
        canonical_url="https://nsearchives.nseindia.com/example.pdf",
        published_at=now,
        retrieved_at=now,
        locator=EvidenceLocator(page=4, section="Financial Results", table="Consolidated P&L"),
        excerpt="Revenue from operations grew 6.4% YoY.",
        verification_status=VerificationStatus.VERIFIED,
        freshness_status=FreshnessStatus.FRESH,
    )
    fact = FactItem(
        fact_id="fact-1",
        symbol="TCS",
        period="Q2 FY27",
        currency="PCT",
        units="percent",
        basis=AccountingBasis.CONSOLIDATED,
        metric="yoy_revenue_growth",
        value=6.4,
        evidence_id=ev.evidence_id,
    )
    brief = AgentBrief(
        agent_role=AgentRole.BULL,
        symbol="TCS",
        claims=[
            CitationRef(
                evidence_id=ev.evidence_id,
                claim_text="TCS delivered 6.4% YoY consolidated revenue growth.",
                numeric_values_cited=[6.4],
            )
        ],
        uncertainties=["US BFSI discretionary spend pace"],
        invalidation_condition="YoY revenue growth falls below 2% for two consecutive quarters.",
    )
    rebuttal = Rebuttal(
        agent_role=AgentRole.SKEPTIC,
        target_role=AgentRole.BULL,
        points=["Top-line growth remains moderate relative to historical double-digit cycles."],
        evidence_ids=[ev.evidence_id],
    )
    synthesis = JudgeSynthesis(
        symbol="TCS",
        strongest_bull="Resilient 6.4% YoY revenue growth and strong cash conversion.",
        strongest_bear="Modest discretionary demand recovery in North America.",
        resolved_disagreements=["Margin stability confirmed in consolidated filing."],
        open_uncertainties=["H2 BFSI deal ramp timing"],
        change_triggers=["Book-to-bill drops below 1.0x"],
        plain_language_thesis="Steady compounder with moderate near-term upside vs NIFTY 50.",
        top_risk="Global IT budget delays.",
        evidence_ids=[ev.evidence_id],
    )
    forecast = ForecastRecord(
        forecast_id="fc-tcs-001",
        analysis_id="run-001",
        symbol="TCS",
        issued_at=now,
        start_session=date(2026, 12, 10),
        end_session=date(2027, 1, 8),
        snapshot_id="snap-001",
        mode=RunMode.FIXTURE,
        probability=0.58,
        baseline_probability=0.50,
        evidence_ids=[ev.evidence_id],
        rationale="Balanced growth slightly ahead of benchmark base rate.",
    )
    resolved = ResolvedForecast(
        forecast_id=forecast.forecast_id,
        symbol="TCS",
        issued_at=now,
        start_session=date(2026, 12, 10),
        end_session=date(2027, 1, 8),
        probability=0.58,
        baseline_probability=0.50,
        stock_return=0.042,
        benchmark_return=0.021,
        excess_return=0.021,
        outcome=1,
        resolved=True,
        brier_score=(0.58 - 1.0) ** 2,
        resolution_status="resolved",
    )
    assert resolved.outcome == 1

    evaluation = EvaluationSummary(
        brier_score=0.21,
        reference_50_brier=0.25,
        base_rate_brier=0.24,
        sample_size=12,
        unresolved_count=2,
        abstained_count=1,
        date_range="2026-06-01 to 2026-12-10",
        evaluation_status=EvaluationStatus.EVALUATED,
    )
    portfolio = PortfolioState(
        nav=1_000_000.0,
        high_water_mark=1_000_000.0,
        drawdown=0.0,
        cash=750_000.0,
        cash_weight=0.75,
        holdings=[
            PortfolioHolding(
                symbol="TCS",
                sector="IT Services",
                shares=62.0,
                avg_cost=4000.0,
                price=4032.25,
                market_value=249_999.5,
                weight=0.25,
            )
        ],
        rule_adjustments=[
            RuleAdjustment(
                symbol="TCS",
                proposed_weight=0.30,
                accepted_weight=0.25,
                rule_name="MAX_POSITION_WEIGHT",
                reason="Clipped proposed 30% weight to 25% single-position cap.",
            )
        ],
    )
    shock_def = StressShock(
        scenario_name="IT Sector -15% Shock",
        sector_shocks={"IT Services": -0.15},
    )
    stress = StressTestResult(
        scenario_name=shock_def.scenario_name,
        sector_shocks=shock_def.sector_shocks,
        starting_nav=1_000_000.0,
        stressed_nav=962_500.0,
        scenario_return_pct=-3.75,
        holding_contributions={"TCS": -37_500.0},
        triggers_hit=[],
        post_stress_drawdown=0.0375,
    )
    bundle = AnalysisBundle(
        metadata=RunMetadata(
            analysis_id="run-001",
            mode=RunMode.FIXTURE,
            snapshot_id="snap-001",
            accepted_evidence_ids=[ev.evidence_id],
            created_at=now,
        ),
        watchlist=DEFAULT_WATCHLIST.all_assets,
        evidence=[ev],
        facts=[fact],
        briefs=[brief],
        rebuttals=[rebuttal],
        syntheses=[synthesis],
        forecasts=[forecast],
        evaluation=evaluation,
        portfolio=portfolio,
        stress_tests=[stress],
    )

    payload = bundle.model_dump_json()
    restored = AnalysisBundle.model_validate_json(payload)
    assert restored == bundle


def test_desk_settings_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("SIGNAL_DESK_MODE", "replay")
    monkeypatch.setenv("SIGNAL_DESK_LLM_PROVIDER", "openai")

    settings = DeskSettings.from_env()
    assert settings.mode == RunMode.REPLAY
    assert settings.has_llm_credentials is False
    assert settings.resolve_path(settings.fixture_dir).is_absolute()

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-placeholder")
    settings_with_key = DeskSettings.from_env()
    assert settings_with_key.has_llm_credentials is True
