"""End-to-end Signal in the Noise desk orchestrator, Market Shock step, and exports."""

from __future__ import annotations

import csv
import io
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import httpx
from pydantic import Field

from signal_desk.adapters import (
    MarketContext,
    PriceSnapshot,
    SnapshotCache,
    load_market_context,
)
from signal_desk.agents import DebateResult, DeskLLMClient, run_debate_for_symbol
from signal_desk.config import DeskSettings, get_settings
from signal_desk.explain import build_beginner_explanation
from signal_desk.forecast import (
    PriorAnalysisState,
    apply_market_shock_with_debate,
    evaluate_walk_forward,
    score_forecasts,
)
from signal_desk.ingestion import ingest_and_verify
from signal_desk.models import (
    AnalysisBundle,
    AssetSpec,
    DeskModel,
    EvaluationSummary,
    EvidenceRecord,
    ForecastRecord,
    FreshnessStatus,
    JudgeSynthesis,
    MarketShockInput,
    PortfolioConfig,
    PortfolioState,
    ResolvedForecast,
    RunMetadata,
    RunMode,
    ShockClassification,
    ShockComparison,
    SourceType,
    StressTestResult,
)
from signal_desk.portfolio import (
    propose_weights_from_forecasts,
    rebalance_portfolio,
    run_default_stress_suite,
)

MAX_SHOCK_INPUT_CHARS = 4000
MAX_SHOCKS_PER_SESSION = 25


class ShockStepRecord(DeskModel):
    """Session-isolated record of a single Market Shock evaluation step."""

    comparison: ShockComparison
    candidate_record: Optional[EvidenceRecord] = None
    target_symbol: str
    before_weights: dict[str, float] = Field(default_factory=dict)
    after_weights: dict[str, float] = Field(default_factory=dict)
    before_portfolio_nav: float = 0.0
    after_portfolio_nav: float = 0.0
    submitted_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class DeskPipelineResult(DeskModel):
    """Complete pipeline state returned by ``run_desk_pipeline`` and updated per session."""

    bundle: AnalysisBundle
    market_context: MarketContext
    verified_evidence: list[EvidenceRecord] = Field(default_factory=list)
    pending_evidence: list[EvidenceRecord] = Field(default_factory=list)
    quarantined_evidence: list[EvidenceRecord] = Field(default_factory=list)
    all_seen_evidence: list[EvidenceRecord] = Field(default_factory=list)
    debates_by_symbol: dict[str, DebateResult] = Field(default_factory=dict)
    resolved_by_symbol: dict[str, list[ResolvedForecast]] = Field(default_factory=dict)
    evaluation_by_symbol: dict[str, EvaluationSummary] = Field(default_factory=dict)
    explanations_en: dict[str, dict[str, str]] = Field(default_factory=dict)
    explanations_hi: dict[str, dict[str, str]] = Field(default_factory=dict)
    proposed_weights: dict[str, float] = Field(default_factory=dict)
    quotes: dict[str, tuple[float, FreshnessStatus, Optional[datetime]]] = Field(default_factory=dict)
    price_context: dict[str, Any] = Field(default_factory=dict)
    shock_steps: list[ShockStepRecord] = Field(default_factory=list)


def _emit_progress(
    callback: Optional[Callable[[str, float], None]],
    label: str,
    fraction: float,
) -> None:
    if callback is not None:
        callback(label, max(0.0, min(1.0, fraction)))


def _align_symbol_and_benchmark(
    stock_snap: PriceSnapshot,
    bench_snap: PriceSnapshot,
) -> tuple[list[Any], list[float], list[float]]:
    if stock_snap.dates == bench_snap.dates:
        return list(stock_snap.dates), list(stock_snap.closes), list(bench_snap.closes)
    stock_map = dict(zip(stock_snap.dates, stock_snap.closes))
    bench_map = dict(zip(bench_snap.dates, bench_snap.closes))
    common_dates = sorted(set(stock_map.keys()) & set(bench_map.keys()))
    return (
        common_dates,
        [stock_map[d] for d in common_dates],
        [bench_map[d] for d in common_dates],
    )


def _build_quotes_map(
    watchlist: list[AssetSpec],
    prices: dict[str, PriceSnapshot],
) -> dict[str, tuple[float, FreshnessStatus, Optional[datetime]]]:
    quotes: dict[str, tuple[float, FreshnessStatus, Optional[datetime]]] = {}
    for asset in watchlist:
        snap = prices.get(asset.symbol)
        if snap is not None:
            quotes[asset.symbol] = (snap.latest_close, snap.freshness_status, snap.quote_timestamp)
    return quotes


def _accepted_weights_from_portfolio(
    watchlist: list[AssetSpec],
    portfolio: Optional[PortfolioState],
) -> dict[str, float]:
    weights = {asset.symbol: 0.0 for asset in watchlist}
    if portfolio is None:
        return weights
    for holding in portfolio.holdings:
        weights[holding.symbol] = round(holding.weight, 6)
    return weights


def _build_explanations_for_watchlist(
    watchlist: list[AssetSpec],
    forecasts: list[ForecastRecord],
    syntheses: list[JudgeSynthesis],
    portfolio: Optional[PortfolioState],
    stress_tests: list[StressTestResult],
    portfolio_config: PortfolioConfig,
) -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]]]:
    explanations_en: dict[str, dict[str, str]] = {}
    explanations_hi: dict[str, dict[str, str]] = {}
    for asset in watchlist:
        sym_upper = asset.symbol.upper()
        fc = max(
            (f for f in forecasts if f.symbol.upper() == sym_upper),
            key=lambda f: f.version,
        )
        syn = next(
            s for s in reversed(syntheses) if (s.symbol or "").upper() == sym_upper
        )
        explanations_en[asset.symbol] = build_beginner_explanation(
            asset=asset,
            synthesis=syn,
            forecast=fc,
            portfolio=portfolio,
            stress_results=stress_tests,
            language="en",
            portfolio_config=portfolio_config,
        )
        explanations_hi[asset.symbol] = build_beginner_explanation(
            asset=asset,
            synthesis=syn,
            forecast=fc,
            portfolio=portfolio,
            stress_results=stress_tests,
            language="hi",
            portfolio_config=portfolio_config,
        )
    return explanations_en, explanations_hi


def run_desk_pipeline(
    settings: Optional[DeskSettings] = None,
    *,
    mode: Optional[RunMode] = None,
    cache: Optional[SnapshotCache] = None,
    now: Optional[datetime] = None,
    stale_after_hours: Optional[float] = None,
    llm_client: Optional[DeskLLMClient] = None,
    progress_callback: Optional[Callable[[str, float], None]] = None,
    prior_portfolio: Optional[PortfolioState] = None,
    analysis_id: Optional[str] = None,
    persist_run: bool = False,
    min_eval_sample_size: Optional[int] = None,
    min_train_obs: Optional[int] = None,
    live_price_client: Optional[httpx.Client] = None,
    live_filing_client: Optional[httpx.Client] = None,
    live_macro_client: Optional[httpx.Client] = None,
) -> DeskPipelineResult:
    """Execute the full research desk pipeline from adapters through explainer."""
    t_start = time.perf_counter()
    base_cfg = settings or get_settings()
    effective_mode = mode or base_cfg.mode
    cfg = base_cfg.model_copy(update={"mode": effective_mode})
    effective_stale = stale_after_hours if stale_after_hours is not None else cfg.stale_after_hours
    effective_min_eval = (
        min_eval_sample_size if min_eval_sample_size is not None else cfg.min_eval_sample_size
    )
    effective_min_train = min_train_obs if min_train_obs is not None else cfg.min_train_obs
    bench_symbol = cfg.watchlist.benchmark.symbol

    _emit_progress(progress_callback, "Loading market prices, filings, macro, and news...", 0.10)
    market_ctx = load_market_context(
        cfg,
        mode=effective_mode,
        cache=cache,
        now=now,
        stale_after_hours=effective_stale,
        rbi_urls=list(cfg.live_rbi_urls),
        live_price_client=live_price_client,
        live_filing_client=live_filing_client,
        live_macro_client=live_macro_client,
    )

    if analysis_id:
        run_id = analysis_id
    elif effective_mode == RunMode.REPLAY and market_ctx.replay_metadata:
        run_id = str(market_ctx.replay_metadata.get("analysis_id") or "replay-20261210-v1")
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_id = f"analysis-{effective_mode.value}-{stamp}"

    _emit_progress(progress_callback, "Running ingestion trust gate & deduplication...", 0.25)
    verified, pending, quarantined = ingest_and_verify(
        market_ctx.evidences,
        trusted_domains=cfg.trusted_primary_domains,
    )
    all_seen = [*verified, *pending, *quarantined]
    accepted_ids = [rec.evidence_id for rec in verified]

    client = llm_client or DeskLLMClient(cfg)
    price_context: dict[str, Any] = {
        "snapshot_id": market_ctx.snapshot_id,
        "prices": {sym: snap.model_dump() for sym, snap in market_ctx.prices.items()},
    }

    equities = list(cfg.watchlist.equities)
    debates_by_symbol: dict[str, DebateResult] = {}
    briefs = []
    rebuttals = []
    syntheses: list[JudgeSynthesis] = []
    forecasts: list[ForecastRecord] = []

    for idx, asset in enumerate(equities):
        frac = 0.35 + (0.25 * (idx + 1) / max(1, len(equities)))
        _emit_progress(progress_callback, f"Running adversarial debate for {asset.symbol}...", frac)
        debate_res = run_debate_for_symbol(
            symbol=asset.symbol,
            asset=asset,
            verified_evidence=verified,
            facts=market_ctx.facts,
            price_context=price_context,
            settings=cfg,
            llm_client=client,
            analysis_id=run_id,
            snapshot_id=market_ctx.snapshot_id,
            forecast_version=1,
        )
        debates_by_symbol[asset.symbol] = debate_res
        briefs.extend(debate_res.briefs)
        rebuttals.extend(debate_res.rebuttals)
        syntheses.append(debate_res.synthesis)
        forecasts.append(debate_res.forecast)

    _emit_progress(progress_callback, "Evaluating purged walk-forward Brier calibration...", 0.70)
    resolved_by_symbol: dict[str, list[ResolvedForecast]] = {}
    evaluation_by_symbol: dict[str, EvaluationSummary] = {}
    all_resolved: list[ResolvedForecast] = []

    bench_snap = market_ctx.prices.get(bench_symbol)
    for asset in equities:
        stock_snap = market_ctx.prices.get(asset.symbol)
        if stock_snap is None or bench_snap is None:
            resolved_by_symbol[asset.symbol] = []
            evaluation_by_symbol[asset.symbol] = score_forecasts(
                [], min_sample_size=effective_min_eval
            )
            continue
        dates, stock_closes, bench_closes = _align_symbol_and_benchmark(stock_snap, bench_snap)
        sym_resolved, sym_eval = evaluate_walk_forward(
            symbol=asset.symbol,
            dates=dates,
            stock_closes=stock_closes,
            bench_closes=bench_closes,
            horizon=cfg.horizon_sessions,
            min_train_obs=effective_min_train,
            benchmark=bench_symbol,
            min_sample_size=effective_min_eval,
        )
        resolved_by_symbol[asset.symbol] = sym_resolved
        evaluation_by_symbol[asset.symbol] = sym_eval
        all_resolved.extend(sym_resolved)

    overall_eval = score_forecasts(all_resolved, min_sample_size=effective_min_eval)

    _emit_progress(
        progress_callback,
        f"Simulating {cfg.portfolio.currency} paper portfolio and stress scenarios...",
        0.85,
    )
    proposed_weights = propose_weights_from_forecasts(forecasts, cfg.portfolio)
    quotes = _build_quotes_map(equities, market_ctx.prices)
    assets_map = {asset.symbol: asset for asset in equities}
    portfolio = rebalance_portfolio(
        proposed_weights=proposed_weights,
        assets=assets_map,
        quotes=quotes,
        config=cfg.portfolio,
        prior_state=prior_portfolio,
        as_of=market_ctx.as_of,
    )
    watchlist_sectors = list(dict.fromkeys(asset.sector for asset in equities))
    stress_tests = run_default_stress_suite(
        portfolio,
        cfg.portfolio,
        watchlist_sectors=watchlist_sectors,
    )

    _emit_progress(progress_callback, "Generating English and Hindi beginner explanations...", 0.95)
    explanations_en, explanations_hi = _build_explanations_for_watchlist(
        equities,
        forecasts,
        syntheses,
        portfolio,
        stress_tests,
        cfg.portfolio,
    )

    latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    metadata = RunMetadata(
        analysis_id=run_id,
        mode=effective_mode,
        model_name=client.effective_model_name,
        provider=client.effective_provider,
        snapshot_id=market_ctx.snapshot_id,
        accepted_evidence_ids=accepted_ids,
        call_count=client.call_count,
        latency_ms=latency_ms,
    )

    bundle = AnalysisBundle(
        metadata=metadata,
        watchlist=equities,
        evidence=all_seen,
        facts=market_ctx.facts,
        briefs=briefs,
        rebuttals=rebuttals,
        syntheses=syntheses,
        forecasts=forecasts,
        resolved_forecasts=all_resolved,
        evaluation=overall_eval,
        portfolio=portfolio,
        stress_tests=stress_tests,
        shock_comparisons=[],
    )

    if persist_run:
        runs_dir = cfg.resolve_path(cfg.runs_dir)
        runs_dir.mkdir(parents=True, exist_ok=True)
        (runs_dir / f"{run_id}.json").write_text(export_bundle_json(bundle), encoding="utf-8")

    _emit_progress(progress_callback, "Analysis complete.", 1.0)
    return DeskPipelineResult(
        bundle=bundle,
        market_context=market_ctx,
        verified_evidence=verified,
        pending_evidence=pending,
        quarantined_evidence=quarantined,
        all_seen_evidence=all_seen,
        debates_by_symbol=debates_by_symbol,
        resolved_by_symbol=resolved_by_symbol,
        evaluation_by_symbol=evaluation_by_symbol,
        explanations_en=explanations_en,
        explanations_hi=explanations_hi,
        proposed_weights=proposed_weights,
        quotes=quotes,
        price_context=price_context,
    )


def _resolve_target_symbol(
    result: DeskPipelineResult,
    shock_input: MarketShockInput,
    target_symbol: Optional[str],
) -> str:
    tracked = [asset.symbol for asset in result.bundle.watchlist]
    tracked_map = {sym.upper(): sym for sym in tracked}
    if shock_input.symbol:
        key = shock_input.symbol.strip().upper()
        if key in tracked_map:
            return tracked_map[key]
        raise ValueError(f"Unknown watchlist symbol '{shock_input.symbol}'. Tracked symbols: {tracked}")
    if target_symbol:
        key = target_symbol.strip().upper()
        if key in tracked_map:
            return tracked_map[key]
    if tracked:
        return tracked[0]
    raise ValueError("Watchlist contains no equity symbols.")


def _replace_symbol_debate_artifacts(
    symbol: str,
    debate_res: DebateResult,
    *,
    debates_by_symbol: dict[str, DebateResult],
    forecasts: list[ForecastRecord],
    syntheses: list[JudgeSynthesis],
    briefs: list[Any],
    rebuttals: list[Any],
) -> tuple[list[ForecastRecord], list[JudgeSynthesis], list[Any], list[Any]]:
    sym_upper = symbol.upper()
    debates_by_symbol[symbol] = debate_res
    new_forecasts = [f for f in forecasts if f.symbol.upper() != sym_upper] + [debate_res.forecast]
    new_syntheses = [s for s in syntheses if (s.symbol or "").upper() != sym_upper] + [debate_res.synthesis]
    new_briefs = [b for b in briefs if (b.symbol or "").upper() != sym_upper] + list(debate_res.briefs)
    # Rebuild bundle.rebuttals from debates_by_symbol in watchlist/dict order
    new_rebuttals = [reb for res in debates_by_symbol.values() for reb in res.rebuttals]
    return new_forecasts, new_syntheses, new_briefs, new_rebuttals


def run_market_shock_step(
    result: DeskPipelineResult,
    shock_input: MarketShockInput,
    *,
    target_symbol: Optional[str] = None,
    settings: Optional[DeskSettings] = None,
    llm_client: Optional[DeskLLMClient] = None,
) -> tuple[DeskPipelineResult, ShockStepRecord]:
    """Evaluate a Market Shock in isolation on a frozen snapshot and return updated session state."""
    base_cfg = settings or get_settings()
    cfg = base_cfg.model_copy(update={"mode": result.bundle.metadata.mode})
    max_shocks = cfg.max_shocks_per_session
    max_chars = cfg.max_shock_input_chars

    if len(result.shock_steps) >= max_shocks:
        raise ValueError(
            f"Session shock limit reached ({max_shocks} submissions per session)."
        )
    if len(shock_input.headline_or_text) > max_chars:
        raise ValueError(
            f"Input exceeds maximum length ({max_chars} characters)."
        )

    resolved_symbol = _resolve_target_symbol(result, shock_input, target_symbol)
    asset = next(
        (a for a in result.bundle.watchlist if a.symbol.upper() == resolved_symbol.upper()),
        cfg.watchlist.get_asset(resolved_symbol),
    )
    if asset is None:
        raise ValueError(f"Unknown watchlist symbol '{resolved_symbol}'")

    prior_forecast = max(
        (f for f in result.bundle.forecasts if f.symbol.upper() == resolved_symbol.upper()),
        key=lambda f: f.version,
    )
    prior_synthesis = next(
        s for s in reversed(result.bundle.syntheses) if (s.symbol or "").upper() == resolved_symbol.upper()
    )
    before_weights = _accepted_weights_from_portfolio(result.bundle.watchlist, result.bundle.portfolio)
    before_nav = result.bundle.portfolio.nav if result.bundle.portfolio is not None else cfg.portfolio.starting_cash

    prior_state = PriorAnalysisState(
        analysis_id=result.bundle.metadata.analysis_id,
        snapshot_id=result.bundle.metadata.snapshot_id,
        forecast=prior_forecast,
        synthesis=prior_synthesis,
        asset=asset,
    )

    comparison, debate_res, candidate_record = apply_market_shock_with_debate(
        shock_input=shock_input,
        symbol=resolved_symbol,
        prior_bundle_state=prior_state,
        verified_evidence=result.verified_evidence,
        all_seen_evidence=result.all_seen_evidence,
        facts=result.bundle.facts,
        price_context=result.price_context,
        settings=cfg,
        llm_client=llm_client,
    )

    verified = list(result.verified_evidence)
    pending = list(result.pending_evidence)
    quarantined = list(result.quarantined_evidence)
    all_seen = list(result.all_seen_evidence)
    bundle_evidence = list(result.bundle.evidence)

    if candidate_record is not None:
        existing_ids = {rec.evidence_id for rec in all_seen}
        if candidate_record.evidence_id not in existing_ids:
            all_seen.append(candidate_record)
            bundle_evidence.append(candidate_record)
        if comparison.classification == ShockClassification.VERIFIED_ACCEPTED:
            verified = [r for r in verified if r.evidence_id != candidate_record.evidence_id]
            verified.insert(0, candidate_record)
        elif comparison.classification == ShockClassification.QUARANTINED:
            if all(r.evidence_id != candidate_record.evidence_id for r in quarantined):
                quarantined.append(candidate_record)
        else:
            if all(r.evidence_id != candidate_record.evidence_id for r in pending):
                pending.append(candidate_record)

    debates_by_symbol = dict(result.debates_by_symbol)
    forecasts = list(result.bundle.forecasts)
    syntheses = list(result.bundle.syntheses)
    briefs = list(result.bundle.briefs)
    rebuttals = list(result.bundle.rebuttals)
    explanations_en = dict(result.explanations_en)
    explanations_hi = dict(result.explanations_hi)
    proposed_weights = dict(result.proposed_weights)
    portfolio = result.bundle.portfolio
    stress_tests = list(result.bundle.stress_tests)
    accepted_ids = list(result.bundle.metadata.accepted_evidence_ids)

    if comparison.classification == ShockClassification.VERIFIED_ACCEPTED and debate_res is not None:
        forecasts, syntheses, briefs, rebuttals = _replace_symbol_debate_artifacts(
            resolved_symbol,
            debate_res,
            debates_by_symbol=debates_by_symbol,
            forecasts=forecasts,
            syntheses=syntheses,
            briefs=briefs,
            rebuttals=rebuttals,
        )
        if candidate_record is not None and candidate_record.evidence_id not in accepted_ids:
            accepted_ids.append(candidate_record.evidence_id)

        # Macro shocks apply across all watchlist symbols on the frozen snapshot
        is_macro_shock = (
            candidate_record is not None
            and (candidate_record.source_type == SourceType.MACRO_RELEASE or candidate_record.symbol is None)
        )
        if is_macro_shock and candidate_record is not None:
            frozen_price_ctx = dict(result.price_context)
            frozen_price_ctx["snapshot_id"] = result.bundle.metadata.snapshot_id
            for other_asset in result.bundle.watchlist:
                if other_asset.symbol.upper() == resolved_symbol.upper():
                    continue
                other_prior_fc = max(
                    (f for f in forecasts if f.symbol.upper() == other_asset.symbol.upper()),
                    key=lambda f: f.version,
                )
                other_debate = run_debate_for_symbol(
                    symbol=other_asset.symbol,
                    asset=other_asset,
                    verified_evidence=verified,
                    facts=result.bundle.facts,
                    price_context=frozen_price_ctx,
                    settings=cfg,
                    llm_client=llm_client,
                    analysis_id=result.bundle.metadata.analysis_id,
                    snapshot_id=result.bundle.metadata.snapshot_id,
                    forecast_version=other_prior_fc.version + 1,
                    prioritized_evidence_ids=[candidate_record.evidence_id],
                )
                forecasts, syntheses, briefs, rebuttals = _replace_symbol_debate_artifacts(
                    other_asset.symbol,
                    other_debate,
                    debates_by_symbol=debates_by_symbol,
                    forecasts=forecasts,
                    syntheses=syntheses,
                    briefs=briefs,
                    rebuttals=rebuttals,
                )

        proposed_weights = propose_weights_from_forecasts(forecasts, cfg.portfolio)
        assets_map = {a.symbol: a for a in result.bundle.watchlist}
        portfolio = rebalance_portfolio(
            proposed_weights=proposed_weights,
            assets=assets_map,
            quotes=result.quotes,
            config=cfg.portfolio,
            prior_state=result.bundle.portfolio,
            as_of=result.market_context.as_of,
        )
        watchlist_sectors = list(dict.fromkeys(a.sector for a in result.bundle.watchlist))
        stress_tests = run_default_stress_suite(
            portfolio,
            cfg.portfolio,
            watchlist_sectors=watchlist_sectors,
        )

        explanations_en, explanations_hi = _build_explanations_for_watchlist(
            result.bundle.watchlist,
            forecasts,
            syntheses,
            portfolio,
            stress_tests,
            cfg.portfolio,
        )

    after_weights = _accepted_weights_from_portfolio(result.bundle.watchlist, portfolio)
    after_nav = portfolio.nav if portfolio is not None else before_nav

    if comparison.classification == ShockClassification.VERIFIED_ACCEPTED:
        w_before = before_weights.get(resolved_symbol, 0.0)
        w_after = after_weights.get(resolved_symbol, 0.0)
        portfolio_msg = (
            f"{comparison.portfolio_impact_summary} "
            f"({resolved_symbol} accepted weight: {w_before:.2%} -> {w_after:.2%}; "
            f"NAV: {cfg.portfolio.currency} {after_nav:,.2f})."
        )
        comparison = comparison.model_copy(update={"portfolio_impact_summary": portfolio_msg})

    step_record = ShockStepRecord(
        comparison=comparison,
        candidate_record=candidate_record,
        target_symbol=resolved_symbol,
        before_weights=before_weights,
        after_weights=after_weights,
        before_portfolio_nav=before_nav,
        after_portfolio_nav=after_nav,
    )

    updated_metadata = result.bundle.metadata.model_copy(
        update={"accepted_evidence_ids": accepted_ids}
    )
    updated_bundle = result.bundle.model_copy(
        update={
            "metadata": updated_metadata,
            "evidence": bundle_evidence,
            "briefs": briefs,
            "rebuttals": rebuttals,
            "syntheses": syntheses,
            "forecasts": forecasts,
            "portfolio": portfolio,
            "stress_tests": stress_tests,
            "shock_comparisons": [*result.bundle.shock_comparisons, comparison],
        }
    )
    updated_result = result.model_copy(
        update={
            "bundle": updated_bundle,
            "verified_evidence": verified,
            "pending_evidence": pending,
            "quarantined_evidence": quarantined,
            "all_seen_evidence": all_seen,
            "debates_by_symbol": debates_by_symbol,
            "explanations_en": explanations_en,
            "explanations_hi": explanations_hi,
            "proposed_weights": proposed_weights,
            "shock_steps": [*result.shock_steps, step_record],
        }
    )
    return updated_result, step_record


def _unwrap_bundle(data: AnalysisBundle | DeskPipelineResult) -> AnalysisBundle:
    return data.bundle if isinstance(data, DeskPipelineResult) else data


def export_bundle_json(data: AnalysisBundle | DeskPipelineResult) -> str:
    """Serialize an AnalysisBundle (or DeskPipelineResult) to formatted JSON."""
    bundle = _unwrap_bundle(data)
    return bundle.model_dump_json(indent=2)


def export_summary_csv(data: AnalysisBundle | DeskPipelineResult) -> str:
    """Export forecasts, portfolio holdings, rule adjustments, stress tests, and shocks as CSV."""
    bundle = _unwrap_bundle(data)
    meta = bundle.metadata

    buf = io.StringIO()
    fieldnames = [
        "analysis_id",
        "mode",
        "snapshot_id",
        "record_type",
        "symbol",
        "label",
        "status",
        "metric_1",
        "metric_2",
        "metric_3",
        "notes",
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()

    def _row(
        record_type: str,
        symbol: str,
        label: str,
        status: str,
        m1: Any = "",
        m2: Any = "",
        m3: Any = "",
        notes: str = "",
    ) -> dict[str, Any]:
        return {
            "analysis_id": meta.analysis_id,
            "mode": meta.mode.value,
            "snapshot_id": meta.snapshot_id,
            "record_type": record_type,
            "symbol": symbol,
            "label": label,
            "status": status,
            "metric_1": m1,
            "metric_2": m2,
            "metric_3": m3,
            "notes": notes,
        }

    for fc in bundle.forecasts:
        writer.writerow(
            _row(
                "forecast",
                fc.symbol,
                f"v{fc.version} ({fc.start_session}..{fc.end_session})",
                "abstained" if fc.abstained else "active",
                fc.probability if fc.probability is not None else "ABSTAINED",
                fc.baseline_probability if fc.baseline_probability is not None else "",
                ",".join(fc.evidence_ids),
                fc.abstention_reason or fc.rationale,
            )
        )

    if bundle.evaluation is not None:
        ev = bundle.evaluation
        writer.writerow(
            _row(
                "evaluation",
                "ALL",
                ev.date_range or "",
                ev.evaluation_status.value,
                ev.brier_score if ev.brier_score is not None else "",
                ev.reference_50_brier if ev.reference_50_brier is not None else "",
                ev.base_rate_brier if ev.base_rate_brier is not None else "",
                ev.notes or "",
            )
        )

    if bundle.portfolio is not None:
        port = bundle.portfolio
        writer.writerow(
            _row(
                "portfolio_summary",
                "PORTFOLIO",
                "INR Paper Portfolio",
                "drawdown_triggered" if port.drawdown_triggered else "normal",
                port.nav,
                port.cash,
                port.drawdown,
                f"cash_weight={port.cash_weight:.4f}",
            )
        )
        for h in port.holdings:
            writer.writerow(
                _row(
                    "holding",
                    h.symbol,
                    h.sector,
                    h.freshness_status.value,
                    h.shares,
                    h.price,
                    h.weight,
                    f"market_value={h.market_value:.2f}",
                )
            )
        for adj in port.rule_adjustments:
            writer.writerow(
                _row(
                    "rule_adjustment",
                    adj.symbol,
                    adj.rule_name,
                    "applied",
                    adj.proposed_weight,
                    adj.accepted_weight,
                    "",
                    adj.reason,
                )
            )

    for st_res in bundle.stress_tests:
        writer.writerow(
            _row(
                "stress_test",
                "PORTFOLIO",
                st_res.scenario_name,
                ",".join(st_res.triggers_hit) or "ok",
                st_res.starting_nav,
                st_res.stressed_nav,
                st_res.scenario_return_pct,
                f"post_stress_dd={st_res.post_stress_drawdown}",
            )
        )

    for comp in bundle.shock_comparisons:
        writer.writerow(
            _row(
                "market_shock",
                comp.shock_item_id,
                comp.frozen_snapshot_id,
                comp.classification.value,
                comp.before_prob if comp.before_prob is not None else "",
                comp.after_prob if comp.after_prob is not None else "",
                comp.delta_pp if comp.delta_pp is not None else "",
                comp.reason,
            )
        )

    return buf.getvalue()
