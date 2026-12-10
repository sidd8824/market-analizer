"""Core Pydantic v2 schemas and domain invariants for Signal in the Noise."""

from __future__ import annotations

from datetime import date, datetime, timezone
from enum import StrEnum
from typing import Any, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_UNKNOWN_STR_TOKENS = {"", "unknown", "n/a", "na", "none", "null", "--", "-"}


def _clean_optional_str(value: Any) -> Optional[str]:
    """Normalize empty or placeholder strings to None."""
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.lower() in _UNKNOWN_STR_TOKENS:
            return None
        return stripped
    return str(value)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class SourceType(StrEnum):
    """Supported primary and secondary evidence source categories."""

    FILING = "filing"
    MACRO_RELEASE = "macro_release"
    PRICE_SNAPSHOT = "price_snapshot"
    NEWS = "news"
    USER_SUBMISSION = "user_submission"


class VerificationStatus(StrEnum):
    """Trust gate classification for an evidence record."""

    VERIFIED = "verified"
    PENDING_VERIFICATION = "pending_verification"
    QUARANTINED = "quarantined"


class FreshnessStatus(StrEnum):
    """Freshness state relative to the analysis snapshot."""

    FRESH = "fresh"
    DELAYED = "delayed"
    STALE = "stale"
    UNKNOWN = "unknown"


class AccountingBasis(StrEnum):
    """Accounting consolidation basis for extracted financial metrics."""

    CONSOLIDATED = "consolidated"
    STANDALONE = "standalone"
    NA = "na"


class AgentRole(StrEnum):
    """Adversarial research desk roles."""

    BULL = "bull"
    BEAR = "bear"
    SKEPTIC = "skeptic"


class RunMode(StrEnum):
    """Execution mode for deterministic reproducibility vs live runs."""

    LIVE = "live"
    REPLAY = "replay"
    FIXTURE = "fixture"


class EvaluationStatus(StrEnum):
    """Status of forecast calibration evaluation."""

    EVALUATED = "evaluated"
    INSUFFICIENT_SAMPLE = "insufficient_sample"
    PENDING_RESOLUTION = "pending_resolution"
    NO_FORECASTS = "no_forecasts"


class ShockClassification(StrEnum):
    """Validation outcome for a submitted market shock item."""

    VERIFIED_ACCEPTED = "verified_accepted"
    PENDING_VERIFICATION = "pending_verification"
    QUARANTINED = "quarantined"
    DUPLICATE_COLLAPSED = "duplicate_collapsed"


class DeskModel(BaseModel):
    """Shared Pydantic v2 base configuration."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )


# ---------------------------------------------------------------------------
# 1. Watchlist & Assets
# ---------------------------------------------------------------------------


class AssetSpec(DeskModel):
    """Definition of a tracked Indian equity or benchmark index."""

    symbol: str = Field(min_length=1, description="Canonical desk symbol, e.g. TCS or ^NSEI.")
    name: str = Field(min_length=1, description="Human-readable company or index name.")
    sector: str = Field(min_length=1, description="Industry sector or 'Benchmark'.")
    exchange: str = Field(default="NSE", min_length=1)
    market_ticker: str = Field(min_length=1, description="Market data ticker, e.g. TCS.NS or ^NSEI.")
    isin: Optional[str] = Field(default=None, description="Optional ISIN identifier.")
    is_benchmark: bool = Field(default=False)


class WatchlistConfig(DeskModel):
    """Configurable watchlist enforcing multi-sector coverage and benchmark."""

    equities: list[AssetSpec] = Field(min_length=1)
    benchmark: AssetSpec

    @model_validator(mode="after")
    def _validate_sector_diversity_and_benchmark(self) -> WatchlistConfig:
        if not self.benchmark.is_benchmark:
            raise ValueError("benchmark asset must have is_benchmark=True")
        equity_symbols = [asset.symbol for asset in self.equities]
        if len(set(equity_symbols)) != len(equity_symbols):
            raise ValueError("watchlist equities must have unique symbols")
        if any(asset.is_benchmark for asset in self.equities):
            raise ValueError("watchlist equities cannot include benchmark assets")
        sectors = {asset.sector for asset in self.equities}
        if len(sectors) < 2:
            raise ValueError("watchlist equities must span at least 2 distinct sectors")
        return self

    @property
    def symbols(self) -> list[str]:
        """Return canonical equity symbols in watchlist order."""
        return [asset.symbol for asset in self.equities]

    @property
    def all_assets(self) -> list[AssetSpec]:
        """Return equities followed by the benchmark asset."""
        return [*self.equities, self.benchmark]

    def get_asset(self, symbol: str) -> Optional[AssetSpec]:
        """Look up an asset by canonical symbol or market ticker."""
        target = symbol.strip().upper()
        for asset in self.all_assets:
            if asset.symbol.upper() == target or asset.market_ticker.upper() == target:
                return asset
        return None


# ---------------------------------------------------------------------------
# 2. Evidence & Facts
# ---------------------------------------------------------------------------


class EvidenceLocator(DeskModel):
    """Structured provenance pointer inside a filing, release, or snapshot."""

    page: Optional[Union[int, str]] = None
    section: Optional[str] = None
    table: Optional[str] = None
    row: Optional[str] = None
    note: Optional[str] = None


class EvidenceRecord(DeskModel):
    """Normalized, verification-gated piece of evidence with stable ID."""

    evidence_id: str = Field(min_length=1)
    publisher: str = Field(min_length=1)
    source_type: SourceType
    symbol: Optional[str] = None
    scope: Optional[str] = None
    canonical_url: str = Field(min_length=1)
    published_at: Optional[Union[datetime, str]] = None
    retrieved_at: datetime = Field(default_factory=_utc_now)
    locator: EvidenceLocator = Field(default_factory=EvidenceLocator)
    excerpt: str = Field(min_length=1)
    verification_status: VerificationStatus
    freshness_status: FreshnessStatus = FreshnessStatus.UNKNOWN
    reason_codes: list[str] = Field(default_factory=list)
    dedup_group_id: Optional[str] = None
    is_synthetic: bool = False
    title: Optional[str] = None
    content_hash: Optional[str] = None

    @field_validator("symbol", "scope", "dedup_group_id", "title", "content_hash", mode="before")
    @classmethod
    def _normalize_optional_strings(cls, value: Any) -> Optional[str]:
        return _clean_optional_str(value)

    @field_validator("published_at", mode="before")
    @classmethod
    def _normalize_published_at(cls, value: Any) -> Optional[Union[datetime, str]]:
        if value is None or isinstance(value, datetime):
            return value
        if isinstance(value, str):
            cleaned = _clean_optional_str(value)
            if cleaned is None:
                return None
            try:
                return datetime.fromisoformat(cleaned.replace("Z", "+00:00"))
            except ValueError:
                return cleaned
        return value

    @field_validator("locator", mode="before")
    @classmethod
    def _coerce_locator(cls, value: Any) -> Any:
        if value is None:
            return EvidenceLocator()
        if isinstance(value, str):
            cleaned = value.strip()
            return EvidenceLocator(section=cleaned) if cleaned else EvidenceLocator()
        return value

    @model_validator(mode="after")
    def _require_symbol_or_scope(self) -> EvidenceRecord:
        if not self.symbol and not self.scope:
            raise ValueError("EvidenceRecord must specify at least one of 'symbol' or 'scope'")
        return self


class FactItem(DeskModel):
    """Structured quantitative or qualitative fact tied to an EvidenceRecord."""

    fact_id: Optional[str] = None
    symbol: Optional[str] = None
    period: str = Field(min_length=1)
    currency: str = Field(default="NA", min_length=1)
    units: str = Field(default="na", min_length=1)
    basis: AccountingBasis = AccountingBasis.NA
    metric: str = Field(min_length=1)
    value: Optional[Union[float, int, str]] = None
    evidence_id: str = Field(min_length=1)
    locator: Optional[EvidenceLocator] = None

    @field_validator("value", mode="before")
    @classmethod
    def _normalize_unknown_value(cls, value: Any) -> Any:
        if isinstance(value, str) and value.strip().lower() in _UNKNOWN_STR_TOKENS:
            return None
        return value

    @field_validator("locator", mode="before")
    @classmethod
    def _coerce_locator(cls, value: Any) -> Any:
        if isinstance(value, str):
            cleaned = value.strip()
            return EvidenceLocator(section=cleaned) if cleaned else None
        return value


# ---------------------------------------------------------------------------
# 3. Debate & Citations
# ---------------------------------------------------------------------------


class CitationRef(DeskModel):
    """Claim grounded in a specific EvidenceRecord and cited numbers."""

    evidence_id: str = Field(min_length=1)
    claim_text: str = Field(min_length=1)
    numeric_values_cited: list[Union[float, int, str]] = Field(default_factory=list)


class AgentBrief(DeskModel):
    """Structured role brief from Bull, Bear, or Skeptic agent."""

    agent_role: AgentRole
    symbol: Optional[str] = None
    claims: list[CitationRef] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    invalidation_condition: str = Field(min_length=1)
    summary: Optional[str] = None


class Rebuttal(DeskModel):
    """Cross-examination response targeting another desk role's brief."""

    agent_role: AgentRole
    target_role: AgentRole
    points: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)


class JudgeSynthesis(DeskModel):
    """Plain-language synthesis reconciling Bull, Bear, and Skeptic views."""

    symbol: Optional[str] = None
    strongest_bull: str = Field(min_length=1)
    strongest_bear: str = Field(min_length=1)
    resolved_disagreements: list[str] = Field(default_factory=list)
    open_uncertainties: list[str] = Field(default_factory=list)
    change_triggers: list[str] = Field(default_factory=list)
    plain_language_thesis: str = Field(min_length=1)
    top_risk: str = Field(min_length=1)
    evidence_ids: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# 4. Forecast Contract & Evaluation
# ---------------------------------------------------------------------------


class ForecastRecord(DeskModel):
    """Falsifiable 20-trading-session outperformance forecast contract."""

    forecast_id: str = Field(min_length=1)
    analysis_id: str = Field(min_length=1)
    version: int = Field(default=1, ge=1)
    event_definition: str = Field(
        default="stock close-to-close return exceeds NIFTY50 over next 20 trading sessions",
        min_length=1,
    )
    symbol: str = Field(min_length=1)
    benchmark: str = Field(default="^NSEI", min_length=1)
    issued_at: datetime = Field(default_factory=_utc_now)
    horizon_sessions: int = Field(default=20, ge=1)
    start_session: date
    end_session: Optional[date] = None
    return_basis: str = Field(default="close_to_close_excess_over_benchmark", min_length=1)
    snapshot_id: str = Field(min_length=1)
    method_version: str = Field(default="v1.0", min_length=1)
    mode: RunMode = RunMode.FIXTURE
    probability: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    abstained: bool = False
    abstention_reason: Optional[str] = None
    evidence_ids: list[str] = Field(default_factory=list)
    rationale: str = Field(min_length=1)
    baseline_probability: Optional[float] = Field(default=None, ge=0.0, le=1.0)

    @field_validator("abstention_reason", mode="before")
    @classmethod
    def _clean_abstention_reason(cls, value: Any) -> Optional[str]:
        return _clean_optional_str(value)

    @model_validator(mode="after")
    def _validate_forecast_contract(self) -> ForecastRecord:
        if self.end_session is not None and self.end_session < self.start_session:
            raise ValueError("end_session cannot precede start_session")
        if self.abstained:
            if self.probability is not None:
                raise ValueError("abstained forecasts must have probability=None")
            if not self.abstention_reason:
                raise ValueError("abstained forecasts must specify a non-empty abstention_reason")
        else:
            if self.probability is None:
                raise ValueError("non-abstained forecasts must provide a probability in [0, 1]")
        return self


class ResolvedForecast(DeskModel):
    """Forecast paired with realized 20-session return outcome and Brier score."""

    forecast_id: str = Field(min_length=1)
    symbol: str = Field(min_length=1)
    benchmark: str = Field(default="^NSEI", min_length=1)
    issued_at: datetime
    start_session: date
    end_session: date
    probability: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    baseline_probability: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    abstained: bool = False
    stock_return: Optional[float] = None
    benchmark_return: Optional[float] = None
    excess_return: Optional[float] = None
    outcome: Optional[Literal[0, 1]] = None
    resolved: bool = False
    brier_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    resolution_status: Literal["resolved", "unresolved", "abstained"] = "unresolved"
    resolution_note: Optional[str] = None

    @model_validator(mode="after")
    def _validate_resolution_consistency(self) -> ResolvedForecast:
        if self.end_session < self.start_session:
            raise ValueError("end_session cannot precede start_session")
        if self.abstained and self.probability is not None:
            raise ValueError("abstained ResolvedForecast must keep probability=None")
        if self.resolved and not self.abstained and self.outcome is None:
            raise ValueError("resolved non-abstained forecast must include binary outcome (0 or 1)")
        return self


class EvaluationSummary(DeskModel):
    """Walk-forward Brier calibration summary against naive baselines."""

    brier_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    reference_50_brier: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    base_rate_brier: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    sample_size: int = Field(default=0, ge=0)
    unresolved_count: int = Field(default=0, ge=0)
    abstained_count: int = Field(default=0, ge=0)
    date_range: Optional[str] = None
    evaluation_status: EvaluationStatus = EvaluationStatus.PENDING_RESOLUTION
    notes: Optional[str] = None


# ---------------------------------------------------------------------------
# 5. Market Shock & Validation
# ---------------------------------------------------------------------------


class MarketShockInput(DeskModel):
    """User-submitted or preset breaking news / shock for verification gating."""

    headline_or_text: str = Field(min_length=1)
    source_url: Optional[str] = None
    symbol: Optional[str] = None
    is_preset: bool = False
    preset_id: Optional[str] = None
    publisher: Optional[str] = None
    published_at: Optional[Union[datetime, str]] = None

    @field_validator("source_url", "symbol", "preset_id", "publisher", mode="before")
    @classmethod
    def _clean_optional_fields(cls, value: Any) -> Optional[str]:
        return _clean_optional_str(value)


class ShockComparison(DeskModel):
    """Before/after comparison proving unverified shocks never move forecasts."""

    analysis_id: str = Field(min_length=1)
    frozen_snapshot_id: str = Field(min_length=1)
    shock_item_id: str = Field(min_length=1)
    classification: ShockClassification
    reason: str = Field(min_length=1)
    evidence_used: list[str] = Field(default_factory=list)
    before_forecast_id: str = Field(min_length=1)
    after_forecast_id: str = Field(min_length=1)
    before_prob: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    after_prob: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    delta_pp: Optional[float] = None
    before_thesis: str = Field(min_length=1)
    after_thesis: str = Field(min_length=1)
    portfolio_impact_summary: str = Field(min_length=1)
    unchanged_enforced: bool = False

    @model_validator(mode="after")
    def _enforce_unchanged_invariant(self) -> ShockComparison:
        non_accepted = {
            ShockClassification.PENDING_VERIFICATION,
            ShockClassification.QUARANTINED,
            ShockClassification.DUPLICATE_COLLAPSED,
        }
        if self.classification in non_accepted:
            if not self.unchanged_enforced:
                raise ValueError(
                    f"classification={self.classification.value} requires unchanged_enforced=True"
                )
            if self.after_prob != self.before_prob:
                raise ValueError(
                    f"classification={self.classification.value} must leave probability unchanged"
                )
            if self.delta_pp is not None and abs(self.delta_pp) > 1e-9:
                raise ValueError(
                    f"classification={self.classification.value} must have delta_pp=0.0 or None"
                )
            if self.after_thesis != self.before_thesis:
                raise ValueError(
                    f"classification={self.classification.value} must leave thesis unchanged"
                )
        return self


# ---------------------------------------------------------------------------
# 6. Portfolio & Stress Test
# ---------------------------------------------------------------------------


class PortfolioConfig(DeskModel):
    """Hard risk limits for the deterministic paper portfolio engine."""

    starting_cash: float = Field(default=1_000_000.0, gt=0.0)
    max_position_weight: float = Field(default=0.25, gt=0.0, le=1.0)
    max_sector_weight: float = Field(default=0.40, gt=0.0, le=1.0)
    drawdown_trigger: float = Field(default=0.10, gt=0.0, lt=1.0)
    drawdown_cash_floor: float = Field(default=0.50, ge=0.0, le=1.0)
    currency: str = Field(default="INR", min_length=1)


class PortfolioHolding(DeskModel):
    """Single equity position valued against the current market snapshot."""

    symbol: str = Field(min_length=1)
    sector: str = Field(min_length=1)
    shares: float = Field(ge=0.0)
    avg_cost: Optional[float] = Field(default=None, ge=0.0)
    price: float = Field(ge=0.0)
    market_value: float = Field(ge=0.0)
    weight: float = Field(ge=0.0, le=1.0)
    freshness_status: FreshnessStatus = FreshnessStatus.FRESH
    price_timestamp: Optional[datetime] = None


class RuleAdjustment(DeskModel):
    """Audit record of a risk rule clipping or rejecting a proposed allocation."""

    symbol: str = Field(min_length=1)
    proposed_weight: float = Field(ge=0.0, le=1.0)
    accepted_weight: float = Field(ge=0.0, le=1.0)
    rule_name: str = Field(min_length=1)
    reason: str = Field(min_length=1)


class PortfolioState(DeskModel):
    """Current paper portfolio valuation, drawdown status, and risk flags."""

    nav: float = Field(ge=0.0)
    high_water_mark: float = Field(ge=0.0)
    drawdown: float = Field(ge=0.0, le=1.0)
    cash: float = Field(ge=0.0)
    cash_weight: float = Field(ge=0.0, le=1.0)
    holdings: list[PortfolioHolding] = Field(default_factory=list)
    rule_adjustments: list[RuleAdjustment] = Field(default_factory=list)
    drawdown_triggered: bool = False
    stale_symbols: list[str] = Field(default_factory=list)
    valuation_notes: list[str] = Field(default_factory=list)
    as_of: Optional[datetime] = None


class StressShock(DeskModel):
    """Deterministic sector/symbol shock scenario for portfolio stress testing."""

    scenario_name: str = Field(min_length=1)
    sector_shocks: dict[str, float] = Field(default_factory=dict)
    symbol_shocks: dict[str, float] = Field(default_factory=dict)
    description: Optional[str] = None


class StressTestResult(DeskModel):
    """Portfolio NAV impact and risk trigger summary under a stress shock."""

    scenario_name: str = Field(min_length=1)
    sector_shocks: dict[str, float] = Field(default_factory=dict)
    symbol_shocks: dict[str, float] = Field(default_factory=dict)
    starting_nav: float = Field(ge=0.0)
    stressed_nav: float = Field(ge=0.0)
    scenario_return_pct: float
    holding_contributions: dict[str, float] = Field(default_factory=dict)
    triggers_hit: list[str] = Field(default_factory=list)
    post_stress_drawdown: Optional[float] = Field(default=None, ge=0.0, le=1.0)


# ---------------------------------------------------------------------------
# 7. Run Metadata & Output
# ---------------------------------------------------------------------------


class RunMetadata(DeskModel):
    """Execution provenance, mode, model, latency, and accepted evidence."""

    analysis_id: str = Field(min_length=1)
    mode: RunMode = RunMode.FIXTURE
    model_name: str = Field(default="deterministic-fallback", min_length=1)
    provider: str = Field(default="local", min_length=1)
    snapshot_id: str = Field(min_length=1)
    accepted_evidence_ids: list[str] = Field(default_factory=list)
    call_count: int = Field(default=0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    created_at: datetime = Field(default_factory=_utc_now)


class AnalysisBundle(DeskModel):
    """End-to-end serialized output of a desk analysis run."""

    metadata: RunMetadata
    watchlist: list[AssetSpec] = Field(default_factory=list)
    evidence: list[EvidenceRecord] = Field(default_factory=list)
    facts: list[FactItem] = Field(default_factory=list)
    briefs: list[AgentBrief] = Field(default_factory=list)
    rebuttals: list[Rebuttal] = Field(default_factory=list)
    syntheses: list[JudgeSynthesis] = Field(default_factory=list)
    forecasts: list[ForecastRecord] = Field(default_factory=list)
    resolved_forecasts: list[ResolvedForecast] = Field(default_factory=list)
    evaluation: Optional[EvaluationSummary] = None
    portfolio: Optional[PortfolioState] = None
    stress_tests: list[StressTestResult] = Field(default_factory=list)
    shock_comparisons: list[ShockComparison] = Field(default_factory=list)
