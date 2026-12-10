"""Data adapters, snapshot cache, and offline/live market context loaders."""

from signal_desk.adapters.base import (
    LiveModeFetchError,
    MarketContext,
    load_market_context,
    load_replay_metadata,
)
from signal_desk.adapters.cache import (
    CachedSnapshot,
    SnapshotCache,
    SnapshotModeMismatchError,
)
from signal_desk.adapters.filings import (
    PayloadBoundsError,
    UntrustedSourceError,
    extract_pdf_text_safe,
    fetch_live_nse_announcements,
    is_allowlisted_url,
    load_fixture_filings,
    sanitize_extracted_text,
)
from signal_desk.adapters.macro import (
    RBI_ALLOWLIST,
    fetch_rbi_press_release,
    load_fixture_macro,
)
from signal_desk.adapters.news import (
    MarketShockPreset,
    count_unique_sources,
    deduplicate_evidence_records,
    load_fixture_news,
    load_market_shock_presets,
    normalize_text_tokens,
)
from signal_desk.adapters.prices import (
    YAHOO_FINANCE_RESEARCH_NOTE,
    PriceFetchError,
    PriceSnapshot,
    apply_freshness_status,
    classify_price_freshness,
    fetch_live_prices,
    load_fixture_prices,
)

__all__ = [
    "CachedSnapshot",
    "LiveModeFetchError",
    "MarketContext",
    "MarketShockPreset",
    "PayloadBoundsError",
    "PriceFetchError",
    "PriceSnapshot",
    "RBI_ALLOWLIST",
    "SnapshotCache",
    "SnapshotModeMismatchError",
    "UntrustedSourceError",
    "YAHOO_FINANCE_RESEARCH_NOTE",
    "apply_freshness_status",
    "classify_price_freshness",
    "count_unique_sources",
    "deduplicate_evidence_records",
    "extract_pdf_text_safe",
    "fetch_live_nse_announcements",
    "fetch_live_prices",
    "fetch_rbi_press_release",
    "is_allowlisted_url",
    "load_fixture_filings",
    "load_fixture_macro",
    "load_fixture_news",
    "load_fixture_prices",
    "load_market_context",
    "load_market_shock_presets",
    "load_replay_metadata",
    "normalize_text_tokens",
    "sanitize_extracted_text",
]
