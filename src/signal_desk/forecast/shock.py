"""Frozen-snapshot Market Shock classification, attribution, and unchanged-gate enforcement."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional, Union

from signal_desk.config import DeskSettings
from signal_desk.ingestion.verifier import classify_shock_input, compute_content_hash

if TYPE_CHECKING:
    from signal_desk.agents.debate import DebateResult
    from signal_desk.agents.llm_client import DeskLLMClient
from signal_desk.models import (
    AnalysisBundle,
    AssetSpec,
    DeskModel,
    EvidenceRecord,
    FactItem,
    ForecastRecord,
    JudgeSynthesis,
    MarketShockInput,
    ShockClassification,
    ShockComparison,
    SourceType,
    VerificationStatus,
)


class PriorAnalysisState(DeskModel):
    """Prior frozen-snapshot state for a single symbol before applying a shock."""

    analysis_id: str
    snapshot_id: str
    forecast: ForecastRecord
    synthesis: JudgeSynthesis
    portfolio_impact_summary: str = "Portfolio allocations unchanged."
    asset: Optional[AssetSpec] = None


def _coerce_model(obj: Any, model_cls: type[DeskModel]) -> Any:
    if isinstance(obj, model_cls):
        return obj
    if isinstance(obj, dict):
        return model_cls.model_validate(obj)
    raise TypeError(f"Expected {model_cls.__name__} or dict, got {type(obj).__name__}")


def _extract_prior_state(
    symbol: str,
    prior_bundle_state: Union[PriorAnalysisState, AnalysisBundle, dict[str, Any]],
    settings: DeskSettings,
) -> PriorAnalysisState:
    if isinstance(prior_bundle_state, PriorAnalysisState):
        return prior_bundle_state

    if isinstance(prior_bundle_state, AnalysisBundle):
        bundle = prior_bundle_state
    elif isinstance(prior_bundle_state, dict) and "metadata" in prior_bundle_state:
        bundle = AnalysisBundle.model_validate(prior_bundle_state)
    elif isinstance(prior_bundle_state, dict):
        forecast = _coerce_model(prior_bundle_state["forecast"], ForecastRecord)
        synthesis = _coerce_model(prior_bundle_state["synthesis"], JudgeSynthesis)
        asset = (
            _coerce_model(prior_bundle_state["asset"], AssetSpec)
            if prior_bundle_state.get("asset") is not None
            else settings.watchlist.get_asset(symbol)
        )
        return PriorAnalysisState(
            analysis_id=str(prior_bundle_state.get("analysis_id") or forecast.analysis_id),
            snapshot_id=str(prior_bundle_state.get("snapshot_id") or forecast.snapshot_id),
            forecast=forecast,
            synthesis=synthesis,
            portfolio_impact_summary=str(
                prior_bundle_state.get("portfolio_impact_summary") or "Portfolio allocations unchanged."
            ),
            asset=asset,
        )
    else:
        raise TypeError(f"Unsupported prior_bundle_state type: {type(prior_bundle_state).__name__}")

    sym_upper = symbol.upper()
    matching_forecasts = [f for f in bundle.forecasts if f.symbol.upper() == sym_upper]
    if not matching_forecasts:
        raise ValueError(f"No prior ForecastRecord found for symbol '{symbol}' in AnalysisBundle")
    latest_forecast = max(matching_forecasts, key=lambda f: f.version)

    matching_syntheses = [s for s in bundle.syntheses if (s.symbol or "").upper() == sym_upper]
    if not matching_syntheses:
        raise ValueError(f"No prior JudgeSynthesis found for symbol '{symbol}' in AnalysisBundle")
    latest_synthesis = matching_syntheses[-1]

    asset = next((a for a in bundle.watchlist if a.symbol.upper() == sym_upper), None) or settings.watchlist.get_asset(symbol)
    return PriorAnalysisState(
        analysis_id=bundle.metadata.analysis_id,
        snapshot_id=bundle.metadata.snapshot_id or latest_forecast.snapshot_id,
        forecast=latest_forecast,
        synthesis=latest_synthesis,
        portfolio_impact_summary="Prior paper portfolio state preserved.",
        asset=asset,
    )


def apply_market_shock_with_debate(
    shock_input: MarketShockInput,
    symbol: str,
    prior_bundle_state: Union[PriorAnalysisState, AnalysisBundle, dict[str, Any]],
    verified_evidence: list[EvidenceRecord],
    all_seen_evidence: list[EvidenceRecord],
    facts: list[FactItem],
    price_context: dict[str, Any],
    settings: DeskSettings,
    llm_client: Optional[DeskLLMClient] = None,
) -> tuple[ShockComparison, Optional[DebateResult], Optional[EvidenceRecord]]:
    """Apply a Market Shock on a frozen snapshot and return comparison, DebateResult, and record."""
    prior = _extract_prior_state(symbol, prior_bundle_state, settings)
    frozen_snapshot_id = prior.snapshot_id
    prior_forecast = prior.forecast
    prior_synthesis = prior.synthesis

    classification, candidate_record, reason_codes = classify_shock_input(
        shock_input,
        existing_records=all_seen_evidence,
        trusted_domains=settings.trusted_primary_domains,
        macro_domains=settings.macro_domains,
    )

    shock_item_id = (
        candidate_record.evidence_id
        if candidate_record is not None
        else f"shock-{compute_content_hash(shock_input.headline_or_text)[:10]}"
    )

    # Hard gate: non-verified/quarantined/duplicate shocks CANNOT change forecast or portfolio.
    if classification in {
        ShockClassification.PENDING_VERIFICATION,
        ShockClassification.QUARANTINED,
        ShockClassification.DUPLICATE_COLLAPSED,
    }:
        reason_text = f"{classification.value}: {'; '.join(reason_codes)}."
        comparison = ShockComparison(
            analysis_id=prior.analysis_id,
            frozen_snapshot_id=frozen_snapshot_id,
            shock_item_id=shock_item_id,
            classification=classification,
            reason=reason_text,
            evidence_used=[],
            before_forecast_id=prior_forecast.forecast_id,
            after_forecast_id=prior_forecast.forecast_id,
            before_prob=prior_forecast.probability,
            after_prob=prior_forecast.probability,
            delta_pp=0.0,
            before_thesis=prior_synthesis.plain_language_thesis,
            after_thesis=prior_synthesis.plain_language_thesis,
            portfolio_impact_summary=(
                f"Unchanged ({classification.value}): forecast, thesis, and portfolio weights preserved."
            ),
            unchanged_enforced=True,
        )
        return comparison, None, candidate_record

    # VERIFIED_ACCEPTED branch: incorporate verified evidence first on the exact frozen snapshot
    assert candidate_record is not None
    asset = prior.asset or settings.watchlist.get_asset(symbol)
    if asset is None:
        raise ValueError(f"Unknown watchlist asset '{symbol}'")

    verified_pool = [
        rec
        for rec in verified_evidence
        if rec.verification_status == VerificationStatus.VERIFIED
        and rec.evidence_id != candidate_record.evidence_id
    ]
    verified_pool.insert(0, candidate_record)

    frozen_price_context = dict(price_context)
    frozen_price_context["snapshot_id"] = frozen_snapshot_id

    from signal_desk.agents.debate import run_debate_for_symbol

    debate_res = run_debate_for_symbol(
        symbol=symbol,
        asset=asset,
        verified_evidence=verified_pool,
        facts=facts,
        price_context=frozen_price_context,
        settings=settings,
        llm_client=llm_client,
        analysis_id=prior.analysis_id,
        snapshot_id=frozen_snapshot_id,
        forecast_version=prior_forecast.version + 1,
        prioritized_evidence_ids=[candidate_record.evidence_id],
    )

    after_forecast = debate_res.forecast
    after_synthesis = debate_res.synthesis

    before_prob = prior_forecast.probability
    after_prob = after_forecast.probability
    if before_prob is not None and after_prob is not None:
        delta_pp: Optional[float] = round((after_prob - before_prob) * 100.0, 2)
    elif before_prob is None and after_prob is None:
        delta_pp = 0.0
    else:
        delta_pp = None

    if candidate_record.source_type == SourceType.MACRO_RELEASE or candidate_record.symbol is None:
        scope_note = (
            f"Verified macro shock ({candidate_record.publisher}) evaluated on frozen snapshot {frozen_snapshot_id}; "
            + (
                f"company-specific probability impact for {symbol} is limited ({delta_pp:+.2f} pp)."
                if delta_pp is not None and abs(delta_pp) < 1.0
                else f"probability shifted by {delta_pp:+.2f} pp for {symbol} ({asset.sector})."
                if delta_pp is not None
                else "abstention status updated."
            )
        )
    elif candidate_record.symbol.upper() != symbol.upper():
        scope_note = (
            f"Verified disclosure pertains to {candidate_record.symbol}; limited direct impact on {symbol} "
            f"(delta={delta_pp if delta_pp is not None else 'N/A'} pp)."
        )
    else:
        scope_note = (
            f"Verified primary disclosure for {symbol} integrated on frozen snapshot {frozen_snapshot_id} "
            f"(delta={delta_pp:+.2f} pp)."
            if delta_pp is not None
            else f"Verified primary disclosure for {symbol} integrated; forecast abstained."
        )

    if delta_pp is not None and abs(delta_pp) > 1e-9:
        portfolio_summary = (
            f"Probability moved {before_prob:.2%} -> {after_prob:.2%} ({delta_pp:+.2f} pp) on frozen snapshot "
            f"{frozen_snapshot_id}; target weight review subject to "
            f"{settings.portfolio.max_position_weight:.0%} position and "
            f"{settings.portfolio.max_sector_weight:.0%} sector caps."
        )
    else:
        portfolio_summary = (
            f"Verified shock reviewed on frozen snapshot {frozen_snapshot_id}; "
            "probability shift was minimal/zero, so portfolio weights require no immediate change."
        )

    comparison = ShockComparison(
        analysis_id=prior.analysis_id,
        frozen_snapshot_id=frozen_snapshot_id,
        shock_item_id=shock_item_id,
        classification=ShockClassification.VERIFIED_ACCEPTED,
        reason=f"{'; '.join(reason_codes)}. {scope_note}",
        evidence_used=[candidate_record.evidence_id],
        before_forecast_id=prior_forecast.forecast_id,
        after_forecast_id=after_forecast.forecast_id,
        before_prob=before_prob,
        after_prob=after_prob,
        delta_pp=delta_pp,
        before_thesis=prior_synthesis.plain_language_thesis,
        after_thesis=after_synthesis.plain_language_thesis,
        portfolio_impact_summary=portfolio_summary,
        unchanged_enforced=False,
    )
    return comparison, debate_res, candidate_record


def apply_market_shock_with_artifacts(
    shock_input: MarketShockInput,
    symbol: str,
    prior_bundle_state: Union[PriorAnalysisState, AnalysisBundle, dict[str, Any]],
    verified_evidence: list[EvidenceRecord],
    all_seen_evidence: list[EvidenceRecord],
    facts: list[FactItem],
    price_context: dict[str, Any],
    settings: DeskSettings,
    llm_client: Optional[DeskLLMClient] = None,
) -> tuple[ShockComparison, Optional[ForecastRecord], Optional[JudgeSynthesis], Optional[EvidenceRecord]]:
    """Apply a Market Shock on a frozen snapshot and return comparison plus optional artifacts."""
    comparison, debate_res, candidate_record = apply_market_shock_with_debate(
        shock_input=shock_input,
        symbol=symbol,
        prior_bundle_state=prior_bundle_state,
        verified_evidence=verified_evidence,
        all_seen_evidence=all_seen_evidence,
        facts=facts,
        price_context=price_context,
        settings=settings,
        llm_client=llm_client,
    )
    if debate_res is None:
        return comparison, None, None, candidate_record
    return comparison, debate_res.forecast, debate_res.synthesis, candidate_record


def apply_market_shock(
    shock_input: MarketShockInput,
    symbol: str,
    prior_bundle_state: Union[PriorAnalysisState, AnalysisBundle, dict[str, Any]],
    verified_evidence: list[EvidenceRecord],
    all_seen_evidence: list[EvidenceRecord],
    facts: list[FactItem],
    price_context: dict[str, Any],
    settings: DeskSettings,
    llm_client: Optional[DeskLLMClient] = None,
) -> ShockComparison:
    """Run Market Shock trust-gating and frozen-snapshot before/after comparison."""
    comparison, _, _, _ = apply_market_shock_with_artifacts(
        shock_input=shock_input,
        symbol=symbol,
        prior_bundle_state=prior_bundle_state,
        verified_evidence=verified_evidence,
        all_seen_evidence=all_seen_evidence,
        facts=facts,
        price_context=price_context,
        settings=settings,
        llm_client=llm_client,
    )
    return comparison
