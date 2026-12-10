"""Adversarial multi-agent debate (Bull, Bear, Skeptic), rebuttal, and Judge synthesis."""

from __future__ import annotations

import math
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from typing import Any, Optional

from pydantic import Field

from signal_desk.agents.llm_client import DeskLLMClient
from signal_desk.config import DeskSettings
from signal_desk.forecast.baseline import compute_trailing_baseline
from signal_desk.forecast.contract import build_event_definition, create_forecast_record
from signal_desk.ingestion.citation_validator import (
    CitationValidationResult,
    extract_numbers_from_text,
    validate_citations,
    validate_synthesis_citations,
)
from signal_desk.ingestion.verifier import sanitize_external_text
from signal_desk.models import (
    AgentBrief,
    AgentRole,
    AssetSpec,
    CitationRef,
    DeskModel,
    EvidenceRecord,
    FactItem,
    ForecastRecord,
    FreshnessStatus,
    JudgeSynthesis,
    Rebuttal,
    SourceType,
    VerificationStatus,
)

_MACRO_SCOPES = frozenset({"MACRO_IN", "INDIA_MACRO", "MARKET", "ALL"})

_POSITIVE_KEYWORDS = (
    "growth",
    "grew",
    "profit",
    "dividend",
    "collaboration",
    "ai-powered",
    "ai-led",
    "selected",
    "revenues",
    "revenue",
    "stable",
    "net profit",
)
_HEADWIND_KEYWORDS = (
    "hike",
    "increase the policy repo rate",
    "calibrated tightening",
    "tightening",
    "exceeding the upper tolerance",
    "cpi",
    "inflation",
    "resignation",
    "provisions",
    "contingencies",
    "headwind",
)
_NEGATION_WORDS = frozenset({"no", "not", "never", "without", "neither", "nor", "averted", "avoided"})
_REVERSAL_WORDS = frozenset({"cooled", "cooling", "eased", "easing", "moderated", "abated", "subsided", "declined", "fell", "dropped", "paused"})
_TOKEN_RE = re.compile(r"[a-z0-9-]+")


class _JudgeDecisionOutput(DeskModel):
    """Structured output schema when Judge runs via live LLM."""

    synthesis: JudgeSynthesis
    probability_adjustment: float = Field(default=0.0, ge=-0.15, le=0.15)
    rationale: str = Field(min_length=1)


class DebateResult(DeskModel):
    """Full debate output, citation audit, synthesis, and versioned ForecastRecord."""

    symbol: str
    briefs: list[AgentBrief] = Field(default_factory=list)
    rebuttals: list[Rebuttal] = Field(default_factory=list)
    synthesis: JudgeSynthesis
    forecast: ForecastRecord
    citation_validation: CitationValidationResult
    synthesis_valid: bool = True
    synthesis_issues: list[str] = Field(default_factory=list)
    used_live_llm: bool = False
    call_count: int = 0
    latency_ms: float = 0.0
    model_name: str = "deterministic-fallback"
    provider: str = "local"


def _parse_date_list(raw_dates: list[Any]) -> list[date]:
    parsed: list[date] = []
    for item in raw_dates:
        if isinstance(item, datetime):
            parsed.append(item.date())
        elif isinstance(item, date):
            parsed.append(item)
        elif isinstance(item, str):
            parsed.append(date.fromisoformat(item.strip()[:10]))
    return parsed


def _read_snapshot_obj(obj: Any) -> tuple[list[date], list[float], FreshnessStatus, Optional[str]]:
    if obj is None:
        return [], [], FreshnessStatus.UNKNOWN, None
    if isinstance(obj, dict):
        dates = _parse_date_list(obj.get("dates") or [])
        closes = [float(x) for x in (obj.get("closes") or [])]
        raw_fresh = obj.get("freshness_status", FreshnessStatus.FRESH)
        freshness = raw_fresh if isinstance(raw_fresh, FreshnessStatus) else FreshnessStatus(str(raw_fresh))
        snap_id = obj.get("snapshot_id")
        return dates, closes, freshness, snap_id

    dates = _parse_date_list(getattr(obj, "dates", []) or [])
    closes = [float(x) for x in (getattr(obj, "closes", []) or [])]
    raw_fresh = getattr(obj, "freshness_status", FreshnessStatus.FRESH)
    freshness = raw_fresh if isinstance(raw_fresh, FreshnessStatus) else FreshnessStatus(str(raw_fresh))
    snap_id = getattr(obj, "snapshot_id", None)
    return dates, closes, freshness, snap_id


def _extract_price_series(
    symbol: str,
    asset: AssetSpec,
    price_context: dict[str, Any],
    benchmark_symbol: str = "^NSEI",
) -> tuple[list[date], list[float], list[float], FreshnessStatus, Optional[str]]:
    """Normalize flexible price_context inputs into aligned dates and closes."""
    if not price_context:
        return [], [], [], FreshnessStatus.UNKNOWN, None

    prices_map = price_context.get("prices") if isinstance(price_context.get("prices"), dict) else price_context
    snap_id = price_context.get("snapshot_id")

    if "stock_closes" in price_context or "symbol_closes" in price_context:
        dates = _parse_date_list(price_context.get("dates") or [])
        stock_closes = [float(x) for x in (price_context.get("stock_closes") or price_context.get("symbol_closes") or [])]
        bench_closes = [float(x) for x in (price_context.get("bench_closes") or [])]
        raw_fresh = price_context.get("freshness_status", FreshnessStatus.FRESH)
        freshness = raw_fresh if isinstance(raw_fresh, FreshnessStatus) else FreshnessStatus(str(raw_fresh))
        return dates, stock_closes, bench_closes, freshness, snap_id

    stock_obj = (
        prices_map.get(symbol)
        or prices_map.get(symbol.upper())
        or prices_map.get(asset.market_ticker)
    )
    bench_obj = (
        prices_map.get(benchmark_symbol)
        or prices_map.get(benchmark_symbol.upper())
        or prices_map.get("NIFTY50")
        or prices_map.get("benchmark")
    )

    if isinstance(stock_obj, list) and isinstance(bench_obj, list):
        dates = _parse_date_list(price_context.get("dates") or [])
        return (
            dates,
            [float(x) for x in stock_obj],
            [float(x) for x in bench_obj],
            FreshnessStatus.FRESH,
            snap_id,
        )

    s_dates, s_closes, s_fresh, s_snap = _read_snapshot_obj(stock_obj)
    b_dates, b_closes, b_fresh, b_snap = _read_snapshot_obj(bench_obj)
    dates = s_dates or b_dates
    freshness = FreshnessStatus.STALE if (s_fresh == FreshnessStatus.STALE or b_fresh == FreshnessStatus.STALE) else s_fresh
    return dates, s_closes, b_closes, freshness, snap_id or s_snap or b_snap


def _prioritize_records(
    records: list[EvidenceRecord],
    prioritized_ids: set[str],
) -> list[EvidenceRecord]:
    if not prioritized_ids:
        return records
    preferred = [r for r in records if r.evidence_id in prioritized_ids]
    rest = [r for r in records if r.evidence_id not in prioritized_ids]
    return [*preferred, *rest]


def _filter_relevant_evidence(
    symbol: str,
    verified_evidence: list[EvidenceRecord],
    prioritized_evidence_ids: Optional[list[str]] = None,
) -> tuple[list[EvidenceRecord], list[EvidenceRecord], list[EvidenceRecord]]:
    sym_upper = symbol.upper()
    verified_only = [
        rec for rec in verified_evidence if rec.verification_status == VerificationStatus.VERIFIED
    ]
    macro_records = [
        rec
        for rec in verified_only
        if rec.source_type == SourceType.MACRO_RELEASE
        or (rec.symbol is None and rec.scope and rec.scope.upper() in _MACRO_SCOPES)
    ]
    macro_ids = {rec.evidence_id for rec in macro_records}
    symbol_records = [
        rec
        for rec in verified_only
        if rec.evidence_id not in macro_ids and rec.symbol and rec.symbol.upper() == sym_upper
    ]
    prio = set(prioritized_evidence_ids or [])
    symbol_sorted = _prioritize_records(symbol_records, prio)
    macro_sorted = _prioritize_records(macro_records, prio)
    relevant_sorted = _prioritize_records([*symbol_sorted, *macro_sorted], prio)
    return symbol_sorted, macro_sorted, relevant_sorted


def _truncate_on_word_boundary(text: str, max_len: int = 160) -> str:
    """Truncate text without splitting numbers or words mid-token."""
    if len(text) <= max_len:
        return text
    cut = text[: max_len - 3]
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    return cut.rstrip(" ,;:-") + "..."


def _unique_source_count(records: list[EvidenceRecord]) -> int:
    keys = {rec.dedup_group_id or rec.evidence_id for rec in records}
    return len(keys)


def _first_grounded_number(rec: EvidenceRecord, linked_facts: list[FactItem]) -> Optional[float]:
    for fact in linked_facts:
        if fact.value is None:
            continue
        if isinstance(fact.value, (int, float)) and not isinstance(fact.value, bool):
            val = float(fact.value)
            if math.isfinite(val):
                return val
        nums = extract_numbers_from_text(str(fact.value))
        if nums:
            return nums[0]
    nums = extract_numbers_from_text(rec.excerpt)
    return nums[0] if nums else None


def _build_citation_from_record(
    rec: EvidenceRecord,
    facts_by_ev: dict[str, list[FactItem]],
    angle_prefix: str,
) -> CitationRef:
    linked = facts_by_ev.get(rec.evidence_id, [])
    cited_nums: list[float] = []
    fact_clause = ""
    for fact in linked:
        if fact.value is not None:
            num = _first_grounded_number(rec, [fact])
            if num is not None:
                cited_nums.append(num)
                metric_label = fact.metric.replace("_", " ")
                unit_str = f" {fact.units}" if fact.units and fact.units != "na" else ""
                fact_clause = f"{metric_label} reported at {num:g}{unit_str} for {fact.period} ({fact.basis.value})"
                break

    if not fact_clause:
        snippet = _truncate_on_word_boundary(sanitize_external_text(rec.excerpt), max_len=150)
        fact_clause = snippet
        # Only attach numbers if they actually appear inside snippet
        snippet_nums = extract_numbers_from_text(snippet)
        if snippet_nums:
            cited_nums.append(snippet_nums[0])

    claim_text = f"{angle_prefix} [{rec.publisher}]: {fact_clause}"
    return CitationRef(
        evidence_id=rec.evidence_id,
        claim_text=claim_text,
        numeric_values_cited=cited_nums[:1],
    )


def _deterministic_brief(
    role: AgentRole,
    symbol: str,
    asset: AssetSpec,
    symbol_records: list[EvidenceRecord],
    macro_records: list[EvidenceRecord],
    facts_by_ev: dict[str, list[FactItem]],
    *,
    bench_name: str = "NIFTY 50",
    horizon_sessions: int = 20,
) -> AgentBrief:
    all_records = [*symbol_records, *macro_records]
    claims: list[CitationRef] = []

    if role == AgentRole.BULL:
        for rec in symbol_records[:2]:
            claims.append(
                _build_citation_from_record(
                    rec,
                    facts_by_ev,
                    f"Constructive {symbol} primary-source evidence",
                )
            )
        if not claims and all_records:
            claims.append(_build_citation_from_record(all_records[0], facts_by_ev, f"Supporting {symbol} evidence"))
        return AgentBrief(
            agent_role=AgentRole.BULL,
            symbol=symbol,
            claims=claims,
            uncertainties=[
                f"Near-term {asset.sector} margin and client/credit demand sensitivity over {horizon_sessions} sessions.",
                f"Benchmark relative moves vs {bench_name} can dominate short {horizon_sessions}-session horizons.",
            ],
            invalidation_condition=(
                f"{symbol} breaks down relative to {bench_name} on deteriorating earnings guidance or negative exchange filing."
            ),
            summary=f"Bull case highlights verified {symbol} operating metrics and primary-source disclosures.",
        )

    if role == AgentRole.BEAR:
        bear_pool = [*macro_records[:1], *symbol_records[:1]] if macro_records else symbol_records[:2]
        for rec in bear_pool:
            prefix = (
                "Macro headwind / policy constraint"
                if rec.symbol is None
                else f"Risk / expectation check for {symbol}"
            )
            claims.append(_build_citation_from_record(rec, facts_by_ev, prefix))
        return AgentBrief(
            agent_role=AgentRole.BEAR,
            symbol=symbol,
            claims=claims,
            uncertainties=[
                "Domestic policy tightening and inflation persistence may cap near-term valuation multiples.",
                f"Short-window equity variance against {bench_name} remains elevated.",
            ],
            invalidation_condition=(
                f"Broad-based sector rally or dovish macro shift lifts {symbol} excess return consistently above {bench_name}."
            ),
            summary=f"Bear case emphasizes macro policy tightening and downside risk for {symbol}.",
        )

    # Skeptic brief
    for rec in all_records[:2]:
        claims.append(
            _build_citation_from_record(
                rec,
                facts_by_ev,
                f"Audit check on {rec.source_type.value} disclosure",
            )
        )
    return AgentBrief(
        agent_role=AgentRole.SKEPTIC,
        symbol=symbol,
        claims=claims,
        uncertainties=[
            f"{horizon_sessions}-trading-session equity outperformance has high noise relative to quarterly fundamentals.",
            "Only verified primary sources are admissible; unverified rumors are excluded.",
        ],
        invalidation_condition=(
            "Fresh verified exchange filing or macro release materially alters earnings or rate expectations."
        ),
        summary=f"Skeptic audits evidence freshness, accounting basis, and short-horizon signal-to-noise for {symbol}.",
    )


def _deterministic_rebuttals(
    symbol: str,
    bull: AgentBrief,
    bear: AgentBrief,
    skeptic: AgentBrief,
    *,
    bench_name: str = "NIFTY 50",
    horizon_sessions: int = 20,
) -> list[Rebuttal]:
    bull_ids = [c.evidence_id for c in bull.claims]
    bear_ids = [c.evidence_id for c in bear.claims]
    skeptic_ids = [c.evidence_id for c in skeptic.claims]
    return [
        Rebuttal(
            agent_role=AgentRole.BULL,
            target_role=AgentRole.BEAR,
            points=[
                f"Verified company disclosures for {symbol} anchor operating execution even under tighter macro conditions."
            ],
            evidence_ids=list(dict.fromkeys([*bull_ids, *bear_ids]))[:3],
        ),
        Rebuttal(
            agent_role=AgentRole.BEAR,
            target_role=AgentRole.BULL,
            points=[
                f"Solid historical results do not guarantee {horizon_sessions}-session outperformance over {bench_name} if macro rates stay tight."
            ],
            evidence_ids=list(dict.fromkeys([*bear_ids, *bull_ids]))[:3],
        ),
        Rebuttal(
            agent_role=AgentRole.SKEPTIC,
            target_role=AgentRole.BULL,
            points=[
                f"Verify whether {symbol}'s cited filing figures are already priced into the trailing {horizon_sessions}-session baseline."
            ],
            evidence_ids=list(dict.fromkeys([*skeptic_ids, *bull_ids]))[:3],
        ),
        Rebuttal(
            agent_role=AgentRole.SKEPTIC,
            target_role=AgentRole.BEAR,
            points=[
                f"Separate sector-specific rate sensitivity from broader index moves already reflected in {bench_name}."
            ],
            evidence_ids=list(dict.fromkeys([*skeptic_ids, *bear_ids]))[:3],
        ),
    ]


def _score_keyword_polarity(text_lower: str) -> tuple[int, int]:
    """Count word-boundary positive and headwind keyword hits with negation/reversal windowing."""
    pos_hits = 0
    neg_hits = 0

    def _is_negated_or_reversed(start_idx: int, end_idx: int) -> bool:
        before_tokens = _TOKEN_RE.findall(text_lower[max(0, start_idx - 40):start_idx])[-3:]
        after_tokens = _TOKEN_RE.findall(text_lower[end_idx:end_idx + 30])[:2]
        return any(tok in _NEGATION_WORDS or tok in _REVERSAL_WORDS for tok in before_tokens) or any(
            tok in _REVERSAL_WORDS for tok in after_tokens
        )

    for kw in _POSITIVE_KEYWORDS:
        pat = re.compile(r"\b" + r"\s+".join(re.escape(p) for p in kw.split()) + r"\b")
        matches = list(pat.finditer(text_lower))
        if not matches:
            continue
        if any(not _is_negated_or_reversed(m.start(), m.end()) for m in matches):
            pos_hits += 1
        else:
            neg_hits += 1

    for kw in _HEADWIND_KEYWORDS:
        pat = re.compile(r"\b" + r"\s+".join(re.escape(p) for p in kw.split()) + r"\b")
        matches = list(pat.finditer(text_lower))
        if not matches:
            continue
        if any(not _is_negated_or_reversed(m.start(), m.end()) for m in matches):
            neg_hits += 1
        else:
            pos_hits += 1

    return pos_hits, neg_hits


def _compute_evidence_tilt(
    asset: AssetSpec,
    relevant_records: list[EvidenceRecord],
    facts: list[FactItem],
    settings: Optional[DeskSettings] = None,
) -> tuple[float, list[str]]:
    """Compute bounded deterministic probability tilt using deduplicated verified records."""
    seen_groups: set[str] = set()
    tilt = 0.0
    notes: list[str] = []

    for rec in relevant_records:
        group_key = rec.dedup_group_id or rec.evidence_id
        if group_key in seen_groups:
            continue
        seen_groups.add(group_key)

        text_lower = f"{rec.title or ''} {rec.excerpt}".lower()
        pos_hits, neg_hits = _score_keyword_polarity(text_lower)
        net_hits = pos_hits - neg_hits

        if rec.source_type == SourceType.MACRO_RELEASE or rec.symbol is None:
            if net_hits < 0:
                delta = (
                    settings.macro_tilt_for_sector(asset.sector)
                    if settings is not None
                    else (-0.045 if asset.sector == "Financial Services" else -0.02)
                )
                tilt += delta
                notes.append(f"Macro tightening signal ({rec.evidence_id}) tilt {delta:+.3f}")
            elif net_hits > 0:
                tilt += 0.02
                notes.append(f"Supportive macro signal ({rec.evidence_id}) tilt +0.020")
        else:
            rec_delta = 0.0
            if net_hits > 0:
                rec_delta = 0.035
            elif net_hits < 0:
                rec_delta = -0.035
            tilt += rec_delta
            if rec_delta != 0.0:
                notes.append(f"Company signal ({rec.evidence_id}) tilt {rec_delta:+.3f}")

    # Small fundamental confirmation boost from verified quantitative facts
    symbol_facts = [f for f in facts if f.symbol and f.symbol.upper() == asset.symbol.upper() and f.value is not None]
    if symbol_facts:
        tilt += 0.01

    return max(-0.12, min(0.12, tilt)), notes


def _build_evidence_prompt(
    symbol: str,
    asset: AssetSpec,
    records: list[EvidenceRecord],
    facts: list[FactItem],
    baseline_prob: float,
    *,
    bench_symbol: str = "^NSEI",
    horizon_sessions: int = 20,
) -> str:
    lines = [
        f"Asset: {asset.name} ({symbol}, Sector: {asset.sector}) vs {bench_symbol}",
        f"Trailing {horizon_sessions}-session empirical baseline probability: {baseline_prob:.3f}",
        "Verified Evidence Records (cite ONLY these evidence_id values):",
    ]
    for rec in records[:6]:
        lines.append(
            f"- [{rec.evidence_id}] ({rec.publisher}, {rec.source_type.value}): "
            f"{_truncate_on_word_boundary(sanitize_external_text(rec.excerpt), max_len=400)}"
        )
    if facts:
        lines.append("Structured Facts:")
        for fact in facts[:10]:
            lines.append(
                f"- [{fact.evidence_id}] {fact.metric}={fact.value} {fact.units} ({fact.period}, {fact.basis.value})"
            )
    return "\n".join(lines)


def _build_abstained_debate_result(
    *,
    symbol: str,
    run_analysis_id: str,
    resolved_snapshot_id: str,
    start_session: date,
    relevant_records: list[EvidenceRecord],
    abstention_reasons: list[str],
    min_sessions: int,
    settings: DeskSettings,
    client: DeskLLMClient,
    forecast_version: int,
    event_definition: str,
) -> DebateResult:
    combined_reason = " ".join(abstention_reasons)
    bench_sym = settings.watchlist.benchmark.symbol
    abstained_briefs = [
        AgentBrief(
            agent_role=role,
            symbol=symbol,
            claims=[],
            uncertainties=[combined_reason],
            invalidation_condition=f"Provide >=2 verified primary sources and >={min_sessions} aligned trading closes.",
            summary=f"{role.value.title()} abstained due to insufficient verified inputs.",
        )
        for role in (AgentRole.BULL, AgentRole.BEAR, AgentRole.SKEPTIC)
    ]
    abstained_synthesis = JudgeSynthesis(
        symbol=symbol,
        strongest_bull="Insufficient verified evidence to construct a grounded bull case.",
        strongest_bear="Insufficient verified evidence to construct a grounded bear case.",
        resolved_disagreements=[],
        open_uncertainties=abstention_reasons,
        change_triggers=["Ingest at least 2 verified primary records and fresh aligned daily closes."],
        plain_language_thesis=f"Abstained on {symbol}: {combined_reason}",
        top_risk=combined_reason,
        evidence_ids=[r.evidence_id for r in relevant_records],
    )
    abstained_forecast = create_forecast_record(
        symbol=symbol,
        analysis_id=run_analysis_id,
        snapshot_id=resolved_snapshot_id,
        start_session=start_session,
        probability=None,
        rationale=f"Explicit abstention: {combined_reason}",
        evidence_ids=[r.evidence_id for r in relevant_records],
        benchmark=bench_sym,
        version=forecast_version,
        horizon_sessions=settings.horizon_sessions,
        mode=settings.mode,
        abstained=True,
        abstention_reason=combined_reason,
        baseline_probability=None,
        method_version=settings.method_version,
        event_definition=event_definition,
    )
    return DebateResult(
        symbol=symbol,
        briefs=abstained_briefs,
        rebuttals=[],
        synthesis=abstained_synthesis,
        forecast=abstained_forecast,
        citation_validation=CitationValidationResult(is_valid=True),
        synthesis_valid=False,
        synthesis_issues=[combined_reason],
        used_live_llm=False,
        call_count=client.call_count,
        latency_ms=client.total_latency_ms,
        model_name=client.effective_model_name,
        provider=client.effective_provider,
    )


def _run_briefs_and_citation_gate(
    *,
    symbol: str,
    asset: AssetSpec,
    symbol_records: list[EvidenceRecord],
    macro_records: list[EvidenceRecord],
    relevant_map: dict[str, EvidenceRecord],
    relevant_facts: list[FactItem],
    facts_by_ev: dict[str, list[FactItem]],
    prompt_context: str,
    settings: DeskSettings,
    client: DeskLLMClient,
) -> tuple[list[AgentBrief], list[Rebuttal], CitationValidationResult]:
    bench_name = settings.watchlist.benchmark.name
    horizon = settings.horizon_sessions

    def _make_role_brief(role: AgentRole) -> AgentBrief:
        fallback = lambda: _deterministic_brief(
            role,
            symbol,
            asset,
            symbol_records,
            macro_records,
            facts_by_ev,
            bench_name=bench_name,
            horizon_sessions=horizon,
        )
        system_prompt = (
            f"You are the {role.value.upper()} analyst on an Indian equity research desk. "
            "Cite ONLY the provided verified evidence_ids and exact numbers from those records."
        )
        brief, _ = client.generate_structured(
            system_prompt=system_prompt,
            user_prompt=prompt_context,
            response_model=AgentBrief,
            fallback_fn=fallback,
        )
        return brief.model_copy(update={"agent_role": role, "symbol": symbol})

    with ThreadPoolExecutor(max_workers=3) as pool:
        fut_bull = pool.submit(_make_role_brief, AgentRole.BULL)
        fut_bear = pool.submit(_make_role_brief, AgentRole.BEAR)
        fut_skeptic = pool.submit(_make_role_brief, AgentRole.SKEPTIC)
        briefs = [fut_bull.result(), fut_bear.result(), fut_skeptic.result()]

    rebuttals = _deterministic_rebuttals(
        symbol,
        briefs[0],
        briefs[1],
        briefs[2],
        bench_name=bench_name,
        horizon_sessions=horizon,
    )

    all_claims = [claim for brief in briefs for claim in brief.claims]
    citation_check = validate_citations(
        all_claims,
        relevant_map,
        relevant_facts,
        strict_entailment=True,
        watchlist=settings.watchlist,
        horizon_sessions=horizon,
        benchmark_name=bench_name,
    )

    if not citation_check.is_valid:
        valid_set = {(c.evidence_id, c.claim_text) for c in citation_check.valid_citations}
        cleaned_briefs: list[AgentBrief] = []
        for brief in briefs:
            kept = [c for c in brief.claims if (c.evidence_id, c.claim_text) in valid_set]
            if not kept:
                kept = _deterministic_brief(
                    brief.agent_role,
                    symbol,
                    asset,
                    symbol_records,
                    macro_records,
                    facts_by_ev,
                    bench_name=bench_name,
                    horizon_sessions=horizon,
                ).claims
            cleaned_briefs.append(brief.model_copy(update={"claims": kept}))
        briefs = cleaned_briefs
        all_claims = [claim for brief in briefs for claim in brief.claims]
        citation_check = validate_citations(
            all_claims,
            relevant_map,
            relevant_facts,
            strict_entailment=True,
            watchlist=settings.watchlist,
            horizon_sessions=horizon,
            benchmark_name=bench_name,
        )

    return briefs, rebuttals, citation_check


def run_debate_for_symbol(
    symbol: str,
    asset: AssetSpec,
    verified_evidence: list[EvidenceRecord],
    facts: list[FactItem],
    price_context: dict[str, Any],
    settings: DeskSettings,
    llm_client: Optional[DeskLLMClient] = None,
    *,
    analysis_id: Optional[str] = None,
    snapshot_id: Optional[str] = None,
    forecast_version: int = 1,
    prioritized_evidence_ids: Optional[list[str]] = None,
) -> DebateResult:
    """Run adversarial Bull/Bear/Skeptic debate, citation gate, and Judge forecast."""
    client = llm_client or DeskLLMClient(settings)
    run_analysis_id = analysis_id or f"run-{symbol.lower()}-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}"
    bench_sym = settings.watchlist.benchmark.symbol
    bench_name = settings.watchlist.benchmark.name
    horizon = settings.horizon_sessions
    event_definition = build_event_definition(benchmark_name=bench_name, horizon_sessions=horizon)

    symbol_records, macro_records, relevant_records = _filter_relevant_evidence(
        symbol, verified_evidence, prioritized_evidence_ids=prioritized_evidence_ids
    )
    relevant_map = {rec.evidence_id: rec for rec in relevant_records}
    relevant_facts = [
        fact
        for fact in facts
        if fact.evidence_id in relevant_map
        and (fact.symbol is None or fact.symbol.upper() == symbol.upper())
    ]
    facts_by_ev: dict[str, list[FactItem]] = {}
    for fact in relevant_facts:
        facts_by_ev.setdefault(fact.evidence_id, []).append(fact)

    dates, stock_closes, bench_closes, price_freshness, ctx_snap_id = _extract_price_series(
        symbol, asset, price_context, benchmark_symbol=bench_sym
    )
    resolved_snapshot_id = snapshot_id or ctx_snap_id or f"snap-{symbol.lower()}-default"

    min_sessions = max(2, horizon + 1)
    unique_count = _unique_source_count(relevant_records)

    abstention_reasons: list[str] = []
    if len(symbol_records) < 1:
        abstention_reasons.append(f"No verified company-specific primary evidence for {symbol}.")
    if unique_count < 2:
        abstention_reasons.append(
            f"Insufficient verified evidence ({unique_count} unique source(s); minimum 2 required)."
        )
    if not stock_closes or not bench_closes or len(stock_closes) != len(bench_closes):
        abstention_reasons.append(f"Aligned close series missing for {symbol} and {bench_sym}.")
    elif len(stock_closes) < min_sessions:
        abstention_reasons.append(
            f"Price history too short ({len(stock_closes)} sessions; minimum {min_sessions} required)."
        )
    elif price_freshness == FreshnessStatus.STALE:
        abstention_reasons.append(f"Price snapshot for {symbol} is marked stale.")

    start_session = dates[-1] if dates else datetime.now(timezone.utc).date()

    if abstention_reasons:
        return _build_abstained_debate_result(
            symbol=symbol,
            run_analysis_id=run_analysis_id,
            resolved_snapshot_id=resolved_snapshot_id,
            start_session=start_session,
            relevant_records=relevant_records,
            abstention_reasons=abstention_reasons,
            min_sessions=min_sessions,
            settings=settings,
            client=client,
            forecast_version=forecast_version,
            event_definition=event_definition,
        )

    baseline_prob = compute_trailing_baseline(
        stock_closes,
        bench_closes,
        as_of_idx=len(stock_closes) - 1,
        horizon=horizon,
        lookback=horizon,
    )
    prompt_context = _build_evidence_prompt(
        symbol,
        asset,
        relevant_records,
        relevant_facts,
        baseline_prob,
        bench_symbol=bench_sym,
        horizon_sessions=horizon,
    )

    briefs, rebuttals, citation_check = _run_briefs_and_citation_gate(
        symbol=symbol,
        asset=asset,
        symbol_records=symbol_records,
        macro_records=macro_records,
        relevant_map=relevant_map,
        relevant_facts=relevant_facts,
        facts_by_ev=facts_by_ev,
        prompt_context=prompt_context,
        settings=settings,
        client=client,
    )

    tilt, tilt_notes = _compute_evidence_tilt(asset, relevant_records, relevant_facts, settings=settings)
    final_prob = round(max(0.10, min(0.90, baseline_prob + tilt)), 4)

    cited_ids = list(dict.fromkeys([c.evidence_id for c in citation_check.valid_citations]))
    if not cited_ids:
        cited_ids = [r.evidence_id for r in relevant_records[:3]]

    prio_set = set(prioritized_evidence_ids or [])
    lead_rec = next(
        (r for r in relevant_records if r.evidence_id in prio_set),
        relevant_records[0],
    )
    if lead_rec.evidence_id not in cited_ids:
        cited_ids = [lead_rec.evidence_id, *cited_ids]
    lead_label = _truncate_on_word_boundary(
        sanitize_external_text(lead_rec.title or lead_rec.publisher),
        max_len=90,
    )

    bull_point = briefs[0].claims[0].claim_text if briefs[0].claims else briefs[0].invalidation_condition
    bear_point = briefs[1].claims[0].claim_text if briefs[1].claims else briefs[1].invalidation_condition
    top_risk = (
        briefs[1].claims[0].claim_text
        if briefs[1].claims
        else f"Macro tightening or sector slowdown causes {symbol} to lag {bench_name}."
    )

    deterministic_synthesis = JudgeSynthesis(
        symbol=symbol,
        strongest_bull=bull_point,
        strongest_bear=bear_point,
        resolved_disagreements=[
            "Both fundamental primary disclosures and macro/index constraints are weighed on the same frozen snapshot."
        ],
        open_uncertainties=[
            *briefs[2].uncertainties[:2],
        ],
        change_triggers=[
            briefs[0].invalidation_condition,
            briefs[1].invalidation_condition,
        ],
        plain_language_thesis=(
            f"For {asset.name} ({symbol}), verified primary evidence led by {lead_rec.evidence_id} "
            f"({lead_label}) provides operating context, balanced against macro and sector risks in "
            f"{asset.sector} relative to {bench_name} over the next {horizon} trading sessions."
        ),
        top_risk=top_risk,
        evidence_ids=cited_ids,
    )

    def _fallback_judge() -> _JudgeDecisionOutput:
        return _JudgeDecisionOutput(
            synthesis=deterministic_synthesis,
            probability_adjustment=tilt,
            rationale=(
                f"Trailing baseline={baseline_prob:.3f}; evidence tilt={tilt:+.3f} "
                f"({'; '.join(tilt_notes) if tilt_notes else 'balanced verified disclosures'})."
            ),
        )

    brief_lines = ["Validated Desk Briefs:"]
    for b in briefs:
        claims_summary = "; ".join(f"[{c.evidence_id}] {c.claim_text}" for c in b.claims)
        brief_lines.append(
            f"- {b.agent_role.value.upper()}: {claims_summary} | Invalidation: {b.invalidation_condition}"
        )
    rebuttal_lines = ["Rebuttal Round:"]
    for reb in rebuttals:
        rebuttal_lines.append(
            f"- {reb.agent_role.value.upper()} -> {reb.target_role.value.upper()}: {' '.join(reb.points)} (evidence: {reb.evidence_ids})"
        )
    judge_prompt = "\n".join([prompt_context, *brief_lines, *rebuttal_lines])

    judge_out, _ = client.generate_structured(
        system_prompt=(
            "You are the independent Judge synthesizing Bull, Bear, and Skeptic briefs. "
            "Cite ONLY verified evidence_ids and numbers actually present in those excerpts."
        ),
        user_prompt=judge_prompt,
        response_model=_JudgeDecisionOutput,
        fallback_fn=_fallback_judge,
    )

    synthesis = judge_out.synthesis.model_copy(update={"symbol": symbol})
    synth_ok, synth_issues = validate_synthesis_citations(
        synthesis,
        relevant_map,
        relevant_facts,
        watchlist=settings.watchlist,
        horizon_sessions=horizon,
        benchmark_name=bench_name,
    )

    if not synth_ok:
        synthesis = deterministic_synthesis
        synth_ok, synth_issues = validate_synthesis_citations(
            synthesis,
            relevant_map,
            relevant_facts,
            watchlist=settings.watchlist,
            horizon_sessions=horizon,
            benchmark_name=bench_name,
        )
        final_prob = round(max(0.10, min(0.90, baseline_prob + tilt)), 4)
        rationale = _fallback_judge().rationale
    else:
        if client.used_live_llm:
            final_prob = round(max(0.10, min(0.90, baseline_prob + judge_out.probability_adjustment)), 4)
        rationale = judge_out.rationale

    if not synth_ok:
        forecast = create_forecast_record(
            symbol=symbol,
            analysis_id=run_analysis_id,
            snapshot_id=resolved_snapshot_id,
            start_session=start_session,
            probability=None,
            rationale=f"Abstained after synthesis citation check failed: {'; '.join(synth_issues)}",
            evidence_ids=cited_ids,
            benchmark=bench_sym,
            version=forecast_version,
            horizon_sessions=horizon,
            mode=settings.mode,
            abstained=True,
            abstention_reason="Final synthesis failed citation grounding.",
            baseline_probability=baseline_prob,
            method_version=settings.method_version,
            event_definition=event_definition,
        )
    else:
        forecast = create_forecast_record(
            symbol=symbol,
            analysis_id=run_analysis_id,
            snapshot_id=resolved_snapshot_id,
            start_session=start_session,
            probability=final_prob,
            rationale=rationale,
            evidence_ids=synthesis.evidence_ids,
            benchmark=bench_sym,
            version=forecast_version,
            horizon_sessions=horizon,
            mode=settings.mode,
            abstained=False,
            baseline_probability=baseline_prob,
            method_version=settings.method_version,
            event_definition=event_definition,
        )

    return DebateResult(
        symbol=symbol,
        briefs=briefs,
        rebuttals=rebuttals,
        synthesis=synthesis,
        forecast=forecast,
        citation_validation=citation_check,
        synthesis_valid=synth_ok,
        synthesis_issues=synth_issues,
        used_live_llm=client.used_live_llm,
        call_count=client.call_count,
        latency_ms=client.total_latency_ms,
        model_name=client.effective_model_name,
        provider=client.effective_provider,
    )
