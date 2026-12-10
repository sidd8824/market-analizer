"""End-to-end custom-watchlist configurability, CLI, and rigor regression tests."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import httpx
import pandas as pd
import pytest

from signal_desk.__main__ import main as cli_main
from signal_desk.adapters import (
    fetch_live_nse_announcements,
    fetch_rbi_press_release,
    load_market_context,
)
from signal_desk.adapters.prices import _fetch_via_yfinance, _parse_yahoo_chart_payload
from signal_desk.agents import DeskLLMClient, run_debate_for_symbol
from signal_desk.agents.debate import _compute_evidence_tilt
from signal_desk.config import DeskSettings
from signal_desk.forecast import evaluate_walk_forward, score_forecasts
from signal_desk.ingestion import (
    extract_numbers_from_text,
    validate_citations,
    validate_synthesis_citations,
)
from signal_desk.models import (
    AccountingBasis,
    AnalysisBundle,
    AssetSpec,
    CitationRef,
    EvaluationStatus,
    EvidenceLocator,
    EvidenceRecord,
    FactItem,
    ForecastRecord,
    FreshnessStatus,
    JudgeSynthesis,
    MarketShockInput,
    PortfolioConfig,
    ResolvedForecast,
    RunMode,
    ShockClassification,
    SourceType,
    StressShock,
    VerificationStatus,
    WatchlistConfig,
)
from signal_desk.pipeline import run_desk_pipeline, run_market_shock_step
from signal_desk.portfolio import rebalance_portfolio, run_default_stress_suite, run_stress_test


def _trading_dates(n: int = 80, start: date = date(2026, 8, 3)) -> list[date]:
    dates: list[date] = []
    cur = start
    while len(dates) < n:
        if cur.weekday() < 5:
            dates.append(cur)
        cur += timedelta(days=1)
    return dates


def _write_custom_fixture_bundle(fixture_dir: Path) -> tuple[WatchlistConfig, PortfolioConfig]:
    fixture_dir.mkdir(parents=True, exist_ok=True)
    watchlist = WatchlistConfig(
        equities=[
            AssetSpec(
                symbol="RELIANCE",
                name="Reliance Industries Limited",
                sector="Energy",
                exchange="NSE",
                market_ticker="RELIANCE.NS",
                is_benchmark=False,
            ),
            AssetSpec(
                symbol="WIPRO",
                name="Wipro Limited",
                sector="IT Services",
                exchange="NSE",
                market_ticker="WIPRO.NS",
                is_benchmark=False,
            ),
            AssetSpec(
                symbol="ICICIBANK",
                name="ICICI Bank Limited",
                sector="Banking",
                exchange="NSE",
                market_ticker="ICICIBANK.NS",
                is_benchmark=False,
            ),
        ],
        benchmark=AssetSpec(
            symbol="^BSESN",
            name="BSE SENSEX",
            sector="Benchmark",
            exchange="BSE",
            market_ticker="^BSESN",
            is_benchmark=True,
        ),
    )
    portfolio_cfg = PortfolioConfig(
        starting_cash=2_000_000.0,
        max_position_weight=0.30,
        max_sector_weight=0.45,
        drawdown_trigger=0.12,
        drawdown_cash_floor=0.40,
        currency="INR",
    )

    dates = _trading_dates(80)
    date_strs = [d.isoformat() for d in dates]
    quote_ts = datetime.combine(dates[-1], datetime.min.time(), tzinfo=timezone.utc).isoformat()
    snap_id = "snap-custom-bsesn-80d"

    def _series_entry(sym: str, ticker: str, base: float, step: float) -> dict:
        closes = [round(base + step * i + (1.5 if i % 4 == 0 else -0.5), 2) for i in range(80)]
        return {
            "symbol": sym,
            "market_ticker": ticker,
            "dates": date_strs,
            "closes": closes,
            "opens": closes,
            "highs": [round(c + 1.0, 2) for c in closes],
            "lows": [round(c - 1.0, 2) for c in closes],
            "volumes": [100_000 + i * 100 for i in range(80)],
            "currency": "INR",
            "timezone": "Asia/Kolkata",
            "source": "Custom Fixture",
            "quote_timestamp": quote_ts,
            "freshness_status": "fresh",
            "snapshot_id": snap_id,
            "is_delayed": False,
            "is_synthetic": False,
        }

    prices_payload = {
        "series": {
            "^BSESN": _series_entry("^BSESN", "^BSESN", 80000.0, 40.0),
            "RELIANCE": _series_entry("RELIANCE", "RELIANCE.NS", 1200.0, 3.8),
            "WIPRO": _series_entry("WIPRO", "WIPRO.NS", 500.0, 1.4),
            "ICICIBANK": _series_entry("ICICIBANK", "ICICIBANK.NS", 1100.0, 2.5),
        }
    }
    (fixture_dir / "prices.json").write_text(json.dumps(prices_payload), encoding="utf-8")

    evidences = [
        {
            "evidence_id": "ev-ril-q2",
            "publisher": "NSE India",
            "source_type": "filing",
            "symbol": "RELIANCE",
            "canonical_url": "https://nsearchives.nseindia.in/corporate/RELIANCE_Q2.pdf",
            "published_at": "2026-10-18T10:00:00+00:00",
            "title": "Reliance Industries Q2 FY27 Results",
            "excerpt": "Reliance Industries Q2 revenue grew to Rs.245,000 crore with net profit of 19,320 crore and strong retail expansion.",
            "verification_status": "verified",
            "freshness_status": "fresh",
            "is_synthetic": False,
        },
        {
            "evidence_id": "ev-wipro-q2",
            "publisher": "NSE India",
            "source_type": "filing",
            "symbol": "WIPRO",
            "canonical_url": "https://nsearchives.nseindia.in/corporate/WIPRO_Q2.pdf",
            "published_at": "2026-10-18T11:00:00+00:00",
            "title": "Wipro Q2 FY27 Results",
            "excerpt": "Wipro reported Q2 FY27 revenue of 22,500 crore and steady dividend payout with AI-led deal wins.",
            "verification_status": "verified",
            "freshness_status": "fresh",
            "is_synthetic": False,
        },
        {
            "evidence_id": "ev-icici-q2",
            "publisher": "NSE India",
            "source_type": "filing",
            "symbol": "ICICIBANK",
            "canonical_url": "https://nsearchives.nseindia.in/corporate/ICICI_Q2.pdf",
            "published_at": "2026-10-19T11:00:00+00:00",
            "title": "ICICI Bank Q2 FY27 Results",
            "excerpt": "ICICI Bank reported Q2 net profit growth of 14.5% to 11,746 crore with stable asset quality.",
            "verification_status": "verified",
            "freshness_status": "fresh",
            "is_synthetic": False,
        },
        {
            "evidence_id": "ev-macro-custom",
            "publisher": "Macro Policy Board",
            "source_type": "macro_release",
            "scope": "MACRO_IN",
            "canonical_url": "https://macro-authority.in/releases/mpc-dec-2026",
            "published_at": "2026-12-04T05:30:00+00:00",
            "title": "Policy Rate Guidance Dec 2026",
            "excerpt": "Policy committee held repo rate steady at 6.00 per cent as inflation cooled toward 4.5 per cent.",
            "verification_status": "verified",
            "freshness_status": "fresh",
            "is_synthetic": False,
        },
    ]
    (fixture_dir / "evidences.json").write_text(json.dumps(evidences), encoding="utf-8")

    facts = [
        {
            "fact_id": "f-ril-rev",
            "symbol": "RELIANCE",
            "period": "Q2 FY27",
            "currency": "INR",
            "units": "crore",
            "basis": "consolidated",
            "metric": "revenue_from_operations",
            "value": 245000.0,
            "evidence_id": "ev-ril-q2",
        },
        {
            "fact_id": "f-icici-pat",
            "symbol": "ICICIBANK",
            "period": "Q2 FY27",
            "currency": "INR",
            "units": "crore",
            "basis": "consolidated",
            "metric": "net_profit",
            "value": 11746.0,
            "evidence_id": "ev-icici-q2",
        },
    ]
    (fixture_dir / "facts.json").write_text(json.dumps(facts), encoding="utf-8")
    (fixture_dir / "market_shock_presets.json").write_text("[]", encoding="utf-8")
    return watchlist, portfolio_cfg


def test_custom_watchlist_end_to_end_via_env_and_shock_propagation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture_dir = tmp_path / "custom_fixtures"
    watchlist, portfolio_cfg = _write_custom_fixture_bundle(fixture_dir)

    wl_path = tmp_path / "watchlist.json"
    wl_path.write_text(watchlist.model_dump_json(), encoding="utf-8")
    pf_path = tmp_path / "portfolio.json"
    pf_path.write_text(portfolio_cfg.model_dump_json(), encoding="utf-8")

    monkeypatch.setenv("SIGNAL_DESK_MODE", "fixture")
    monkeypatch.setenv("SIGNAL_DESK_FIXTURE_DIR", str(fixture_dir))
    monkeypatch.setenv("SIGNAL_DESK_WATCHLIST_JSON", str(wl_path))
    monkeypatch.setenv("SIGNAL_DESK_PORTFOLIO_JSON", str(pf_path))
    monkeypatch.setenv("SIGNAL_DESK_HORIZON_SESSIONS", "10")
    monkeypatch.setenv("SIGNAL_DESK_TRUSTED_DOMAINS", "nsearchives.nseindia.in,macro-authority.in,ril.com")
    monkeypatch.setenv("SIGNAL_DESK_MACRO_DOMAINS", "macro-authority.in")
    monkeypatch.setenv("SIGNAL_DESK_HTTP_TIMEOUT_S", "30.0")
    monkeypatch.setenv("SIGNAL_DESK_SECTOR_MACRO_TILTS_JSON", json.dumps({"Banking": -0.05}))

    cfg = DeskSettings.from_env()
    assert cfg.watchlist.symbols == ["RELIANCE", "WIPRO", "ICICIBANK"]
    assert cfg.watchlist.benchmark.symbol == "^BSESN"
    assert cfg.horizon_sessions == 10
    assert cfg.portfolio.starting_cash == 2_000_000.0
    assert cfg.macro_tilt_for_sector("Banking") == -0.05
    assert DeskLLMClient(cfg).timeout_s == 30.0

    # Zero-leakage check against default fixture tickers
    base_res = run_desk_pipeline(
        cfg,
        now=datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc),
    )
    assert [a.symbol for a in base_res.bundle.watchlist] == ["RELIANCE", "WIPRO", "ICICIBANK"]
    for fc in base_res.bundle.forecasts:
        assert fc.abstained is False
        assert fc.benchmark == "^BSESN"
        assert fc.horizon_sessions == 10
        assert "BSE SENSEX" in fc.event_definition
        assert "10 trading sessions" in fc.event_definition
        assert "NIFTY 50" not in fc.event_definition

    stress_names = [s.scenario_name for s in base_res.bundle.stress_tests]
    assert "Energy -15% Shock" in stress_names
    assert "IT Services -15% Shock" in stress_names
    assert "Banking -15% Shock" in stress_names
    assert "Broad Market -18% Risk-Off" in stress_names
    assert all("Financial Services" not in name for name in stress_names)

    # Unknown symbol in MarketShockInput must fail explicitly rather than falling back to TCS/RELIANCE
    with pytest.raises(ValueError, match="Unknown watchlist symbol"):
        run_market_shock_step(
            base_res,
            MarketShockInput(headline_or_text="Random update", symbol="TCS"),
            settings=cfg,
        )

    # Company-specific verified shock updates briefs, rebuttals, synthesis, and after_thesis
    ril_before_thesis = base_res.debates_by_symbol["RELIANCE"].synthesis.plain_language_thesis
    ril_shock = MarketShockInput(
        headline_or_text="Reliance Industries announces 18,500 crore green energy capex milestone on Oct 2026.",
        source_url="https://www.ril.com/investor-updates/2026-capex",
        publisher="Reliance Industries IR",
        symbol="RELIANCE",
    )
    after_ril, ril_step = run_market_shock_step(base_res, ril_shock, settings=cfg)
    assert ril_step.comparison.classification == ShockClassification.VERIFIED_ACCEPTED
    assert ril_step.comparison.before_thesis == ril_before_thesis
    assert ril_step.comparison.after_thesis != ril_before_thesis
    assert ril_step.candidate_record is not None
    shock_id = ril_step.candidate_record.evidence_id
    assert shock_id in after_ril.debates_by_symbol["RELIANCE"].synthesis.evidence_ids
    assert any(
        c.evidence_id == shock_id
        for b in after_ril.debates_by_symbol["RELIANCE"].briefs
        for c in b.claims
    )

    # Macro shock on custom macro domain propagates across ALL watchlist symbols
    before_wipro_v = after_ril.debates_by_symbol["WIPRO"].forecast.version
    before_icici_v = after_ril.debates_by_symbol["ICICIBANK"].forecast.version
    macro_shock = MarketShockInput(
        headline_or_text="Macro Policy Board announced 50 bps repo rate hike and calibrated tightening on Dec 08, 2026.",
        source_url="https://macro-authority.in/releases/emergency-hike-2026",
        publisher="Macro Policy Board",
        symbol="RELIANCE",
    )
    after_macro, macro_step = run_market_shock_step(after_ril, macro_shock, settings=cfg)
    assert macro_step.comparison.classification == ShockClassification.VERIFIED_ACCEPTED
    assert after_macro.debates_by_symbol["WIPRO"].forecast.version == before_wipro_v + 1
    assert after_macro.debates_by_symbol["ICICIBANK"].forecast.version == before_icici_v + 1
    assert after_macro.debates_by_symbol["ICICIBANK"].forecast.probability < after_ril.debates_by_symbol["ICICIBANK"].forecast.probability


def test_headless_cli_and_watchlist_fixture_mismatch_warning(tmp_path: Path) -> None:
    fixture_dir = tmp_path / "custom_fixtures"
    watchlist, _ = _write_custom_fixture_bundle(fixture_dir)
    wl_path = tmp_path / "wl.json"
    wl_path.write_text(watchlist.model_dump_json(), encoding="utf-8")

    # 1. Watchlist mismatch against default data/fixtures emits explicit warning
    mismatch_cfg = DeskSettings(mode=RunMode.FIXTURE, watchlist=watchlist)
    ctx = load_market_context(mismatch_cfg, mode=RunMode.FIXTURE)
    assert any("RELIANCE" in w and "missing from offline fixture" in w for w in ctx.warnings)

    # 2. Headless CLI writes valid JSON & CSV without Streamlit
    out_json = tmp_path / "out" / "bundle.json"
    out_csv = tmp_path / "out" / "summary.csv"
    rc = cli_main(
        [
            "--mode",
            "fixture",
            "--horizon",
            "15",
            "--output-json",
            str(out_json),
            "--output-csv",
            str(out_csv),
        ]
    )
    assert rc == 0
    bundle = AnalysisBundle.model_validate_json(out_json.read_text(encoding="utf-8"))
    assert len(bundle.forecasts) == 3
    assert all(f.horizon_sessions == 15 for f in bundle.forecasts)
    assert "analysis_id" in out_csv.read_text(encoding="utf-8")

    # 3. `python -m signal_desk` subprocess check (zero localhost/streamlit needed)
    proc = subprocess.run(
        [sys.executable, "-m", "signal_desk", "--mode", "fixture", "--output-json", "-"],
        capture_output=True,
        text=True,
        check=True,
    )
    parsed = AnalysisBundle.model_validate_json(proc.stdout)
    assert parsed.metadata.mode == RunMode.FIXTURE


def test_correctness_fixes_prices_evaluator_citations_debate_and_simulator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Yahoo chart payload prefers adjclose when present
    now_ts = int(datetime(2026, 12, 10, 6, 0, tzinfo=timezone.utc).timestamp())
    payload = {
        "chart": {
            "result": [
                {
                    "meta": {"currency": "INR", "exchangeTimezoneName": "Asia/Kolkata", "regularMarketTime": now_ts},
                    "timestamp": [now_ts - 86400, now_ts],
                    "indicators": {
                        "quote": [{"close": [200.0, 200.0], "open": [200.0, 200.0], "high": [200.0, 200.0], "low": [200.0, 200.0], "volume": [10, 10]}],
                        "adjclose": [{"adjclose": [100.0, 200.0]}],
                    },
                }
            ]
        }
    }
    snap = _parse_yahoo_chart_payload(
        payload,
        symbol="TEST",
        market_ticker="TEST.NS",
        snapshot_id="snap-adj",
        now=datetime(2026, 12, 10, 6, 5, tzinfo=timezone.utc),
        stale_after_hours=72.0,
    )
    assert snap.closes == [100.0, 200.0]

    # 2. yfinance fallback uses auto_adjust=True and hist.index[-1] for freshness (stale data flagged STALE)
    stale_bar_dt = pd.Timestamp("2026-11-01 15:30:00", tz="Asia/Kolkata")
    fake_hist = pd.DataFrame(
        {"Open": [100.0], "High": [101.0], "Low": [99.0], "Close": [100.5], "Volume": [500]},
        index=pd.DatetimeIndex([stale_bar_dt]),
    )
    seen_calls: list[dict] = []

    class _FakeTicker:
        def __init__(self, ticker: str) -> None:
            self.ticker = ticker

        def history(self, **kwargs):  # type: ignore[no-untyped-def]
            seen_calls.append(kwargs)
            return fake_hist

    monkeypatch.setitem(sys.modules, "yfinance", SimpleNamespace(Ticker=_FakeTicker))
    yf_snap = _fetch_via_yfinance(
        "TEST.NS",
        symbol="TEST",
        snapshot_id="snap-yf",
        range_str="6mo",
        interval="1d",
        now=datetime(2026, 12, 10, 6, 0, tzinfo=timezone.utc),
        stale_after_hours=72.0,
    )
    assert seen_calls[0]["auto_adjust"] is True
    assert yf_snap.freshness_status == FreshnessStatus.STALE

    # 3. Filing & macro live adapters compute freshness from published_at
    def _old_filing_handler(request: httpx.Request) -> httpx.Response:
        if "corporate-announcements" in str(request.url):
            return httpx.Response(
                200,
                json=[{"seq_id": "1", "symbol": "TCS", "desc": "Old", "attchmntText": "Old filing 2025", "an_dt": "01-Jan-2025 10:00:00"}],
                request=request,
            )
        return httpx.Response(200, text="ok", request=request)

    with httpx.Client(transport=httpx.MockTransport(_old_filing_handler)) as fc:
        old_anns = fetch_live_nse_announcements(
            "TCS",
            client=fc,
            now=datetime(2026, 12, 10, 6, 0, tzinfo=timezone.utc),
        )
        assert old_anns[0].freshness_status == FreshnessStatus.STALE

    def _old_rbi_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text="<html><body><h1>MPC</h1><p>Date : Nov 01, 2026</p><p>Repo 6.00 per cent.</p></body></html>",
            request=request,
        )

    with httpx.Client(transport=httpx.MockTransport(_old_rbi_handler)) as mc:
        old_rbi = fetch_rbi_press_release(
            "https://www.rbi.org.in/scripts/bs_pressreleasedisplay.aspx?prid=64116",
            client=mc,
            now=datetime(2026, 12, 10, 6, 0, tzinfo=timezone.utc),
        )
        assert old_rbi.freshness_status == FreshnessStatus.STALE

    # 4. Evaluator tie threshold & date_range consistency
    dates = _trading_dates(35)
    stock_tie = [100.0] * 35
    bench_tie = [200.0] * 35
    stock_tie[30] = 100.0 + 5e-11  # excess_ret = 5e-13 <= 1e-12
    res_tie, eval_tie = evaluate_walk_forward(
        "TIE",
        dates,
        stock_tie,
        bench_tie,
        horizon=10,
        min_train_obs=20,
    )
    resolved_tie = [r for r in res_tie if r.resolved]
    assert resolved_tie[0].outcome == 0
    assert resolved_tie[0].resolution_note == "Tie resolves to 0."
    assert eval_tie.evaluation_status == EvaluationStatus.EVALUATED
    assert eval_tie.date_range == f"{resolved_tie[0].start_session.isoformat()} to {resolved_tie[-1].end_session.isoformat()}"

    # Symbol-scoped base rate fallback in score_forecasts
    s_items = [
        ResolvedForecast(
            forecast_id="f1",
            symbol="AAA",
            issued_at=datetime(2026, 9, 1, tzinfo=timezone.utc),
            start_session=date(2026, 9, 1),
            end_session=date(2026, 9, 15),
            probability=0.6,
            outcome=1,
            resolved=True,
        ),
        ResolvedForecast(
            forecast_id="f2",
            symbol="BBB",
            issued_at=datetime(2026, 9, 20, tzinfo=timezone.utc),
            start_session=date(2026, 9, 20),
            end_session=date(2026, 10, 5),
            probability=0.5,
            outcome=0,
            resolved=True,
        ),
    ]
    # For BBB with no prior BBB history, base_probs uses 0.5 (brier=0.25), not AAA's (1+1)/(1+2)=0.667
    s_eval = score_forecasts(s_items, min_sample_size=2)
    assert s_eval.base_rate_brier == pytest.approx(0.25, abs=1e-6)

    # 5. Citation validator: signed numbers, currency prefixes, dynamic horizon/benchmark, synthesis fields
    assert extract_numbers_from_text("Revenue Rs.73,188 crore and INR42.50 EPS, FY27 v1.2.3") == [73188.0, 42.5]
    assert extract_numbers_from_text("Profit fell -12% vs +12%") == [-12.0, 12.0]

    ev_neg = EvidenceRecord(
        evidence_id="ev-neg-1",
        publisher="NSE India",
        source_type=SourceType.FILING,
        symbol="WIPRO",
        canonical_url="https://nsearchives.nseindia.in/wipro.pdf",
        excerpt="Wipro reported net profit decline of -12% YoY in Q2 FY27.",
        verification_status=VerificationStatus.VERIFIED,
    )
    bad_sign_cite = validate_citations(
        [CitationRef(evidence_id="ev-neg-1", claim_text="Wipro profit rose +12% in Q2 FY27.", numeric_values_cited=["+12%"])],
        [ev_neg],
        [],
        strict_entailment=True,
    )
    assert bad_sign_cite.is_valid is False

    bad_synth = JudgeSynthesis(
        symbol="WIPRO",
        strongest_bull="Wipro reported decline of -12%.",
        strongest_bear="Wipro reported decline of -12%.",
        resolved_disagreements=["Margin dropped 99%."],
        plain_language_thesis="Wipro vs BSE 500 over next 10 trading sessions.",
        top_risk="Decline of -12%.",
        evidence_ids=["ev-neg-1"],
    )
    ok_s, issues_s = validate_synthesis_citations(
        bad_synth,
        [ev_neg],
        [],
        horizon_sessions=10,
        benchmark_name="BSE 500",
    )
    assert ok_s is False
    assert any("resolved_disagreements[0]" in i for i in issues_s)

    # 6. Debate tilt negation handling
    cooled_macro = EvidenceRecord(
        evidence_id="ev-cooled-1",
        publisher="RBI",
        source_type=SourceType.MACRO_RELEASE,
        scope="MACRO_IN",
        canonical_url="https://www.rbi.org.in/1",
        excerpt="Inflation cooled and there was no hike in policy rate; growth remained stable.",
        verification_status=VerificationStatus.VERIFIED,
    )
    custom_asset = AssetSpec(
        symbol="ICICIBANK",
        name="ICICI Bank Limited",
        sector="Banking",
        market_ticker="ICICIBANK.NS",
    )
    tilt_val, _ = _compute_evidence_tilt(custom_asset, [cooled_macro], [], settings=DeskSettings())
    assert tilt_val > 0.0

    # 7. Simulator case-normalization, whole-share floor audit, and StressTestResult.symbol_shocks
    fc_lower = ForecastRecord(
        forecast_id="fc-1",
        analysis_id="run-1",
        symbol="tcs",
        start_session=date(2026, 12, 10),
        snapshot_id="snap-1",
        probability=0.70,
        rationale="Bullish.",
    )
    fc_upper = fc_lower.model_copy(update={"symbol": "TCS", "version": 2, "probability": 0.55})
    prop = rebalance_portfolio_weights = None
    from signal_desk.portfolio import propose_weights_from_forecasts

    prop_w = propose_weights_from_forecasts([fc_lower, fc_upper], PortfolioConfig())
    assert prop_w == {"TCS": pytest.approx(0.10)}

    small_cfg = PortfolioConfig(starting_cash=1_000.0)
    tiny_port = rebalance_portfolio(
        proposed_weights={"RELIANCE": 0.10},
        assets={"RELIANCE": AssetSpec(symbol="RELIANCE", name="Reliance", sector="Energy", market_ticker="RELIANCE.NS")},
        quotes={"RELIANCE": (5000.0, FreshnessStatus.FRESH, datetime(2026, 12, 10, tzinfo=timezone.utc))},
        config=small_cfg,
    )
    assert tiny_port.holdings == []
    assert any(adj.rule_name == "whole_share_floor" for adj in tiny_port.rule_adjustments)
    assert any("below 1 share price" in note for note in tiny_port.valuation_notes)

    stress_res = run_stress_test(
        tiny_port,
        StressShock(scenario_name="Sym", symbol_shocks={"RELIANCE": -0.10}),
        small_cfg,
    )
    assert stress_res.symbol_shocks == {"RELIANCE": -0.10}


def test_streamlit_app_honors_custom_watchlist_and_startup_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from streamlit.testing.v1 import AppTest

    from signal_desk.config import get_settings

    # 1. Verify startup mode honors SIGNAL_DESK_MODE=replay
    monkeypatch.setenv("SIGNAL_DESK_MODE", "replay")
    get_settings.cache_clear()
    try:
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        at_replay = AppTest.from_file(app_path, default_timeout=20)
        at_replay.run()
        assert not at_replay.exception
        assert at_replay.session_state["desk_result"].bundle.metadata.mode == RunMode.REPLAY
    finally:
        monkeypatch.delenv("SIGNAL_DESK_MODE", raising=False)
        get_settings.cache_clear()

    # 2. Verify custom watchlist + dynamic sector sliders render cleanly in AppTest
    fixture_dir = tmp_path / "ui_custom_fixtures"
    watchlist, _ = _write_custom_fixture_bundle(fixture_dir)
    wl_path = tmp_path / "ui_wl.json"
    wl_path.write_text(watchlist.model_dump_json(), encoding="utf-8")

    monkeypatch.setenv("SIGNAL_DESK_MODE", "fixture")
    monkeypatch.setenv("SIGNAL_DESK_FIXTURE_DIR", str(fixture_dir))
    monkeypatch.setenv("SIGNAL_DESK_WATCHLIST_JSON", str(wl_path))
    monkeypatch.setenv("SIGNAL_DESK_TRUSTED_DOMAINS", "nsearchives.nseindia.in,macro-authority.in")
    monkeypatch.setenv("SIGNAL_DESK_MACRO_DOMAINS", "macro-authority.in")
    get_settings.cache_clear()
    try:
        at_custom = AppTest.from_file(app_path, default_timeout=20)
        at_custom.run()
        assert not at_custom.exception
        slider_labels = {s.label for s in at_custom.tabs[2].slider}
        assert {"Energy Shock (%)", "IT Services Shock (%)", "Banking Shock (%)"} <= slider_labels
        assert "Financial Services Shock (%)" not in slider_labels
    finally:
        get_settings.cache_clear()
