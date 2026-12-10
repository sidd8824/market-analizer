"""Unit tests for offline/live LLM client, multi-agent debate, baseline, contract, and walk-forward evaluation."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pytest
from sklearn.metrics import brier_score_loss

from signal_desk.agents import DeskLLMClient, run_debate_for_symbol
from signal_desk.config import DEFAULT_WATCHLIST, DeskSettings
from signal_desk.forecast import (
    compute_trailing_baseline,
    create_forecast_record,
    evaluate_walk_forward,
    score_forecasts,
)
from signal_desk.models import (
    AccountingBasis,
    EvaluationStatus,
    EvidenceLocator,
    EvidenceRecord,
    FactItem,
    FreshnessStatus,
    ResolvedForecast,
    RunMode,
    SourceType,
    VerificationStatus,
)


def _sample_trading_dates(n: int = 126, start: date = date(2026, 6, 10)) -> list[date]:
    dates: list[date] = []
    cur = start
    while len(dates) < n:
        if cur.weekday() < 5:
            dates.append(cur)
        cur += timedelta(days=1)
    return dates


def _sample_price_series(n: int = 126) -> tuple[list[date], list[float], list[float]]:
    dates = _sample_trading_dates(n)
    bench = [24500.0 + 10.0 * i + (25.0 if i % 5 == 0 else -10.0) for i in range(n)]
    stock = [2500.0 + 2.2 * i + (12.0 if i % 4 == 0 else -4.0) for i in range(n)]
    return dates, stock, bench


def _sample_evidence_and_facts() -> tuple[list[EvidenceRecord], list[FactItem]]:
    tcs_ev = EvidenceRecord(
        evidence_id="ev-tcs-q2",
        publisher="NSE India",
        source_type=SourceType.FILING,
        symbol="TCS",
        canonical_url="https://nsearchives.nseindia.com/corporate/TCS_CORPCS_08102026153124_Post_BM_SE_Letter_fin.pdf",
        published_at=datetime(2026, 10, 8, 10, 10, tzinfo=timezone.utc),
        locator=EvidenceLocator(page=8, section="Consolidated Results"),
        excerpt=(
            "TCS reported Q2 FY27 consolidated revenue from operations of 73,188 crore "
            "and profit for the period of 13,934 crore with basic EPS of 38.37 INR."
        ),
        verification_status=VerificationStatus.VERIFIED,
        freshness_status=FreshnessStatus.FRESH,
    )
    rbi_ev = EvidenceRecord(
        evidence_id="ev-rbi-1638",
        publisher="Reserve Bank of India",
        source_type=SourceType.MACRO_RELEASE,
        scope="MACRO_IN",
        canonical_url="https://www.rbi.org.in/scripts/bs_pressreleasedisplay.aspx?prid=64116",
        published_at=datetime(2026, 12, 4, 5, 30, tzinfo=timezone.utc),
        locator=EvidenceLocator(section="Monetary Policy Decisions, Para 2"),
        excerpt=(
            "MPC voted to increase the policy repo rate by 50 bps to 6.00 per cent "
            "and decided to retain the stance of calibrated tightening."
        ),
        verification_status=VerificationStatus.VERIFIED,
        freshness_status=FreshnessStatus.FRESH,
    )
    facts = [
        FactItem(
            fact_id="fact-tcs-rev",
            symbol="TCS",
            period="Q2 FY27",
            currency="INR",
            units="crore",
            basis=AccountingBasis.CONSOLIDATED,
            metric="revenue_from_operations",
            value=73188.0,
            evidence_id=tcs_ev.evidence_id,
        ),
        FactItem(
            fact_id="fact-rbi-repo",
            symbol=None,
            period="Dec 2026",
            currency="PCT",
            units="percent",
            basis=AccountingBasis.NA,
            metric="policy_repo_rate",
            value=6.00,
            evidence_id=rbi_ev.evidence_id,
        ),
    ]
    return [tcs_ev, rbi_ev], facts


def test_llm_client_never_claims_live_when_offline_or_key_missing() -> None:
    settings_fix = DeskSettings(mode=RunMode.FIXTURE, openai_api_key="sk-should-not-run")
    client_fix = DeskLLMClient(settings_fix)
    assert client_fix.is_live_enabled is False
    assert client_fix.effective_provider == "local"
    assert client_fix.effective_model_name == "deterministic-fallback"

    settings_live_no_key = DeskSettings(mode=RunMode.LIVE, openai_api_key=None, gemini_api_key=None)
    client_nokey = DeskLLMClient(settings_live_no_key)
    assert client_nokey.is_live_enabled is False
    assert client_nokey.used_live_llm is False
    assert client_nokey.call_count == 0


def test_debate_runs_parallel_briefs_rebuttals_judge_and_passes_citations() -> None:
    dates, stock, bench = _sample_price_series(80)
    evidences, facts = _sample_evidence_and_facts()
    asset = DEFAULT_WATCHLIST.get_asset("TCS")
    assert asset is not None

    settings = DeskSettings(mode=RunMode.FIXTURE)
    price_ctx = {
        "dates": dates,
        "TCS": {"dates": dates, "closes": stock, "freshness_status": FreshnessStatus.FRESH, "snapshot_id": "snap-1"},
        "^NSEI": {"dates": dates, "closes": bench, "freshness_status": FreshnessStatus.FRESH, "snapshot_id": "snap-1"},
    }

    res = run_debate_for_symbol(
        symbol="TCS",
        asset=asset,
        verified_evidence=evidences,
        facts=facts,
        price_context=price_ctx,
        settings=settings,
    )

    assert len(res.briefs) == 3
    assert {b.agent_role.value for b in res.briefs} == {"bull", "bear", "skeptic"}
    assert len(res.rebuttals) >= 3
    assert res.citation_validation.is_valid is True
    assert res.synthesis_valid is True
    assert res.used_live_llm is False
    assert res.provider == "local"
    assert res.forecast.abstained is False
    assert res.forecast.probability is not None
    assert 0.0 <= res.forecast.probability <= 1.0
    assert res.forecast.snapshot_id == "snap-1"


def test_debate_abstains_on_insufficient_evidence_or_short_prices() -> None:
    dates, stock, bench = _sample_price_series(80)
    evidences, facts = _sample_evidence_and_facts()
    asset = DEFAULT_WATCHLIST.get_asset("TCS")
    assert asset is not None
    settings = DeskSettings(mode=RunMode.FIXTURE)

    price_ctx = {"dates": dates, "stock_closes": stock, "bench_closes": bench}

    # Case 1: Only 1 verified record (<2 minimum) -> explicit abstention
    res_one_ev = run_debate_for_symbol(
        symbol="TCS",
        asset=asset,
        verified_evidence=[evidences[0]],
        facts=facts,
        price_context=price_ctx,
        settings=settings,
    )
    assert res_one_ev.forecast.abstained is True
    assert res_one_ev.forecast.probability is None
    assert res_one_ev.forecast.abstention_reason is not None

    # Case 2: Duplicate records sharing same dedup_group_id count as 1 unique source -> abstain
    dup_a = evidences[0].model_copy(update={"dedup_group_id": "grp-1"})
    dup_b = evidences[0].model_copy(update={"evidence_id": "ev-tcs-q2-copy", "dedup_group_id": "grp-1"})
    res_dup_only = run_debate_for_symbol(
        symbol="TCS",
        asset=asset,
        verified_evidence=[dup_a, dup_b],
        facts=facts,
        price_context=price_ctx,
        settings=settings,
    )
    assert res_dup_only.forecast.abstained is True
    assert res_dup_only.forecast.probability is None

    # Case 3: Price history too short (<21 sessions) -> abstain
    short_ctx = {"dates": dates[:10], "stock_closes": stock[:10], "bench_closes": bench[:10]}
    res_short = run_debate_for_symbol(
        symbol="TCS",
        asset=asset,
        verified_evidence=evidences,
        facts=facts,
        price_context=short_ctx,
        settings=settings,
    )
    assert res_short.forecast.abstained is True
    assert res_short.forecast.probability is None
    assert "too short" in (res_short.forecast.abstention_reason or "").lower()


def test_trailing_baseline_zero_future_leakage() -> None:
    _, stock_orig, bench_orig = _sample_price_series(100)
    as_of = 55

    p_orig = compute_trailing_baseline(stock_orig, bench_orig, as_of_idx=as_of, horizon=20, lookback=20)

    # Corrupt all future observations > as_of_idx dramatically
    stock_mut = list(stock_orig)
    bench_mut = list(bench_orig)
    for idx in range(as_of + 1, len(stock_mut)):
        stock_mut[idx] = 1_000_000.0 if idx % 2 == 0 else 0.01
        bench_mut[idx] = 0.01 if idx % 2 == 0 else 1_000_000.0

    p_mut = compute_trailing_baseline(stock_mut, bench_mut, as_of_idx=as_of, horizon=20, lookback=20)
    assert p_orig == p_mut
    assert 0.05 <= p_orig <= 0.95


def test_walk_forward_evaluation_purged_windows_and_exact_brier() -> None:
    dates, stock, bench = _sample_price_series(126)
    resolved, summary = evaluate_walk_forward(
        symbol="TCS",
        dates=dates,
        stock_closes=stock,
        bench_closes=bench,
        horizon=20,
        min_train_obs=40,
    )

    # For n=126, min_train_obs=40, step=20: k=40,60,80,100 resolve; k=120 is unresolved.
    resolved_only = [r for r in resolved if r.resolved]
    unresolved_only = [r for r in resolved if not r.resolved and not r.abstained]
    assert len(resolved_only) == 4
    assert len(unresolved_only) == 1

    # Verify non-overlapping forecast windows
    for i in range(1, len(resolved_only)):
        assert resolved_only[i].start_session >= resolved_only[i - 1].end_session

    # Verify exact match with sklearn brier_score_loss
    expected_brier = brier_score_loss(
        [r.outcome for r in resolved_only],
        [r.probability for r in resolved_only],
    )
    expected_ref50 = brier_score_loss(
        [r.outcome for r in resolved_only],
        [0.5] * len(resolved_only),
    )
    assert summary.evaluation_status == EvaluationStatus.EVALUATED
    assert summary.sample_size == 4
    assert summary.unresolved_count == 1
    assert summary.brier_score == pytest.approx(expected_brier, abs=1e-6)
    assert summary.reference_50_brier == pytest.approx(expected_ref50, abs=1e-6)
    assert summary.base_rate_brier is not None

    # Insufficient sample / no forecasts never invent scores
    empty_summary = score_forecasts([])
    assert empty_summary.evaluation_status == EvaluationStatus.NO_FORECASTS
    assert empty_summary.brier_score is None

    short_resolved, short_summary = evaluate_walk_forward(
        symbol="TCS",
        dates=dates[:30],
        stock_closes=stock[:30],
        bench_closes=bench[:30],
        horizon=20,
        min_train_obs=40,
    )
    assert short_resolved == []
    assert short_summary.evaluation_status == EvaluationStatus.INSUFFICIENT_SAMPLE
    assert short_summary.brier_score is None


def test_forecast_contract_tie_rule_and_versioning() -> None:
    dates = _sample_trading_dates(50)
    # Exact tie on returns -> outcome must be 0 ("exceeds" is strict >)
    flat_stock = [100.0] * 50
    flat_bench = [200.0] * 50
    resolved, _ = evaluate_walk_forward(
        symbol="TCS",
        dates=dates,
        stock_closes=flat_stock,
        bench_closes=flat_bench,
        horizon=10,
        min_train_obs=20,
    )
    assert any(r.resolved for r in resolved)
    assert all(r.outcome == 0 for r in resolved if r.resolved)

    fc = create_forecast_record(
        symbol="TCS",
        analysis_id="run-123",
        snapshot_id="snap-123",
        start_session=dates[0],
        probability=0.55,
        rationale="Grounded test contract.",
        evidence_ids=["ev-tcs-q2"],
        trading_dates=dates,
        horizon_sessions=20,
        version=2,
    )
    assert fc.version == 2
    assert fc.end_session == dates[20]


def test_debate_rejects_hallucinated_live_citations_and_falls_back() -> None:
    from signal_desk.models import AgentBrief, AgentRole, CitationRef

    seen_judge_prompts: list[str] = []

    class _HallucinatingLLMClient(DeskLLMClient):
        @property
        def is_live_enabled(self) -> bool:
            return True

        def generate_structured(self, *, system_prompt, user_prompt, response_model, fallback_fn):
            if response_model is AgentBrief:
                return (
                    AgentBrief(
                        agent_role=AgentRole.BULL,
                        symbol="TCS",
                        claims=[
                            CitationRef(
                                evidence_id="ev-hallucinated-999",
                                claim_text="TCS revenue grew 999%.",
                                numeric_values_cited=[999],
                            )
                        ],
                        uncertainties=["Mock uncertainty"],
                        invalidation_condition="Mock invalidation",
                    ),
                    True,
                )
            seen_judge_prompts.append(user_prompt)
            return fallback_fn(), False

    dates, stock, bench = _sample_price_series(80)
    evidences, facts = _sample_evidence_and_facts()
    asset = DEFAULT_WATCHLIST.get_asset("TCS")
    assert asset is not None
    settings = DeskSettings(mode=RunMode.LIVE, openai_api_key="sk-mock")
    client = _HallucinatingLLMClient(settings)
    price_ctx = {"dates": dates, "stock_closes": stock, "bench_closes": bench}

    res = run_debate_for_symbol(
        symbol="TCS",
        asset=asset,
        verified_evidence=evidences,
        facts=facts,
        price_context=price_ctx,
        settings=settings,
        llm_client=client,
    )
    assert res.citation_validation.is_valid is True
    assert res.synthesis_valid is True
    for brief in res.briefs:
        assert all(c.evidence_id != "ev-hallucinated-999" for c in brief.claims)
    assert len(seen_judge_prompts) == 1
    assert "Validated Desk Briefs:" in seen_judge_prompts[0]
    assert "Rebuttal Round:" in seen_judge_prompts[0]


def test_debate_truncation_preserves_word_and_number_boundaries() -> None:
    dates, stock, bench = _sample_price_series(80)
    # Place "2015" right across index 146..150 to verify truncation never splits "2015" -> "201"
    prefix = "HDFC Bank SEBI LODR Regulation 30 intimation regarding postal ballot notice under Companies Act disclosure rules and listing framework circular "
    assert 130 < len(prefix) < 147
    padding = "x" * (145 - len(prefix))
    excerpt = f"{prefix}{padding} 2015 management rules and shareholder approval on Dec 09, 2026."
    long_ev = EvidenceRecord(
        evidence_id="ev-hdfcbank-nse-2026-12-09-pb",
        publisher="NSE India",
        source_type=SourceType.FILING,
        symbol="HDFCBANK",
        canonical_url="https://nsearchives.nseindia.in/corporate/HDFCBANK3_09122026160728.pdf",
        excerpt=excerpt,
        verification_status=VerificationStatus.VERIFIED,
        freshness_status=FreshnessStatus.FRESH,
    )
    _, facts = _sample_evidence_and_facts()
    macro_ev = _sample_evidence_and_facts()[0][1]
    asset = DEFAULT_WATCHLIST.get_asset("HDFCBANK")
    assert asset is not None

    res = run_debate_for_symbol(
        symbol="HDFCBANK",
        asset=asset,
        verified_evidence=[long_ev, macro_ev],
        facts=facts,
        price_context={"dates": dates, "stock_closes": stock, "bench_closes": bench},
        settings=DeskSettings(mode=RunMode.FIXTURE),
    )
    assert res.citation_validation.is_valid is True
    assert res.citation_validation.entailment_warnings == []
    for brief in res.briefs:
        for claim in brief.claims:
            assert " 201..." not in claim.claim_text
