"""Unified market context loader enforcing strict LIVE vs REPLAY vs FIXTURE isolation."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Optional

import httpx
from pydantic import Field

from signal_desk.adapters.cache import SnapshotCache
from signal_desk.adapters.filings import (
    fetch_live_nse_announcements,
    load_fixture_filings,
)
from signal_desk.adapters.macro import fetch_rbi_press_release, load_fixture_macro
from signal_desk.adapters.news import deduplicate_evidence_records, load_fixture_news
from signal_desk.adapters.prices import (
    PriceFetchError,
    PriceSnapshot,
    fetch_live_prices,
    load_fixture_prices,
)
from signal_desk.config import DEFAULT_LIVE_RBI_URLS, DeskSettings, get_settings
from signal_desk.models import DeskModel, EvidenceRecord, FactItem, FreshnessStatus, RunMode


class LiveModeFetchError(RuntimeError):
    """Raised when RunMode.LIVE cannot retrieve required live data (never falls back to fixtures)."""


class MarketContext(DeskModel):
    """Unified point-in-time market bundle returned by load_market_context."""

    mode: RunMode
    snapshot_id: str = Field(min_length=1)
    as_of: datetime
    prices: dict[str, PriceSnapshot] = Field(default_factory=dict)
    evidences: list[EvidenceRecord] = Field(default_factory=list)
    facts: list[FactItem] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    replay_metadata: Optional[dict[str, Any]] = None


def load_replay_metadata(settings: Optional[DeskSettings] = None) -> dict[str, Any]:
    """Load pre-recorded deterministic replay metadata from data/fixtures/replay_analysis.json."""
    cfg = settings or get_settings()
    replay_path = cfg.resolve_path(cfg.fixture_dir) / "replay_analysis.json"
    if not replay_path.exists():
        raise FileNotFoundError(f"Replay metadata fixture not found: {replay_path}")
    payload = json.loads(replay_path.read_text(encoding="utf-8"))
    if payload.get("mode") != RunMode.REPLAY.value:
        raise ValueError(
            f"replay_analysis.json must declare mode='replay', got {payload.get('mode')!r}"
        )
    return payload


def _collect_freshness_warnings(
    prices: dict[str, PriceSnapshot],
    evidences: list[EvidenceRecord],
) -> list[str]:
    warnings: list[str] = []
    for symbol, snap in prices.items():
        if snap.freshness_status == FreshnessStatus.STALE:
            warnings.append(f"Price snapshot for {symbol} is STALE: {snap.delay_note or ''}".strip())
        elif snap.freshness_status == FreshnessStatus.DELAYED:
            warnings.append(
                f"Price snapshot for {symbol} is DELAYED: {snap.delay_note or ''}".strip()
            )
    for ev in evidences:
        if ev.freshness_status == FreshnessStatus.STALE:
            warnings.append(f"Evidence {ev.evidence_id} is marked STALE.")
    return warnings


def _collect_watchlist_fixture_warnings(
    cfg: DeskSettings,
    prices: dict[str, PriceSnapshot],
    replay_metadata: Optional[dict[str, Any]],
) -> list[str]:
    warnings: list[str] = []
    for asset in cfg.watchlist.all_assets:
        if asset.symbol not in prices:
            warnings.append(
                f"Watchlist asset '{asset.symbol}' is missing from offline fixture prices.json; "
                "downstream forecast will abstain unless matching fixture_dir or LIVE mode is used."
            )
    if replay_metadata is not None:
        meta_syms = replay_metadata.get("watchlist_symbols")
        if isinstance(meta_syms, list) and set(meta_syms) != set(cfg.watchlist.symbols):
            warnings.append(
                f"Replay metadata watchlist {meta_syms} differs from configured watchlist {cfg.watchlist.symbols}."
            )
        meta_bench = replay_metadata.get("benchmark")
        if meta_bench and meta_bench != cfg.watchlist.benchmark.symbol:
            warnings.append(
                f"Replay metadata benchmark {meta_bench!r} differs from configured benchmark {cfg.watchlist.benchmark.symbol!r}."
            )
    return warnings


def _load_offline_fixture_context(
    cfg: DeskSettings,
    *,
    effective_mode: RunMode,
    now: Optional[datetime],
    stale_after_hours: float,
    replay_metadata: Optional[dict[str, Any]] = None,
) -> MarketContext:
    prices = load_fixture_prices(
        cfg,
        now=now,
        stale_after_hours=stale_after_hours,
        delayed_after_minutes=cfg.delayed_after_minutes,
    )
    filing_ev, filing_facts = load_fixture_filings(cfg)
    macro_ev, macro_facts = load_fixture_macro(cfg)
    news_ev = load_fixture_news(cfg)

    all_evidences = deduplicate_evidence_records([*macro_ev, *filing_ev, *news_ev])
    all_facts = [*macro_facts, *filing_facts]

    snapshot_ids = {snap.snapshot_id for snap in prices.values()}
    snapshot_id = next(iter(snapshot_ids)) if snapshot_ids else "snap-fixture-empty"
    if replay_metadata is not None:
        expected_snap = replay_metadata.get("snapshot_id")
        if expected_snap and expected_snap != snapshot_id:
            raise ValueError(
                f"Replay snapshot_id mismatch: expected {expected_snap!r}, got {snapshot_id!r}"
            )

    warnings = _collect_watchlist_fixture_warnings(cfg, prices, replay_metadata)
    warnings.extend(_collect_freshness_warnings(prices, all_evidences))
    as_of = max((s.quote_timestamp for s in prices.values()), default=datetime.now(timezone.utc))

    return MarketContext(
        mode=effective_mode,
        snapshot_id=snapshot_id,
        as_of=as_of,
        prices=prices,
        evidences=all_evidences,
        facts=all_facts,
        warnings=list(dict.fromkeys(warnings)),
        replay_metadata=replay_metadata,
    )


def load_market_context(
    settings: Optional[DeskSettings] = None,
    mode: Optional[RunMode] = None,
    *,
    cache: Optional[SnapshotCache] = None,
    now: Optional[datetime] = None,
    stale_after_hours: Optional[float] = None,
    rbi_urls: Optional[list[str]] = None,
    live_price_client: Optional[httpx.Client] = None,
    live_filing_client: Optional[httpx.Client] = None,
    live_macro_client: Optional[httpx.Client] = None,
) -> MarketContext:
    """Load MarketContext under strict RunMode isolation (LIVE never mixes with FIXTURE)."""
    cfg = settings or get_settings()
    effective_mode = mode or cfg.mode
    effective_stale = stale_after_hours if stale_after_hours is not None else cfg.stale_after_hours

    if effective_mode == RunMode.FIXTURE:
        return _load_offline_fixture_context(
            cfg,
            effective_mode=RunMode.FIXTURE,
            now=now,
            stale_after_hours=effective_stale,
        )

    if effective_mode == RunMode.REPLAY:
        replay_meta = load_replay_metadata(cfg)
        return _load_offline_fixture_context(
            cfg,
            effective_mode=RunMode.REPLAY,
            now=now,
            stale_after_hours=effective_stale,
            replay_metadata=replay_meta,
        )

    # RunMode.LIVE: strictly live sources only; NEVER silently mix or fall back to fixtures.
    fetch_now = now or datetime.now(timezone.utc)
    if fetch_now.tzinfo is None:
        fetch_now = fetch_now.replace(tzinfo=timezone.utc)
    else:
        fetch_now = fetch_now.astimezone(timezone.utc)

    try:
        prices = fetch_live_prices(
            cfg.watchlist,
            settings=cfg,
            client=live_price_client,
            use_yfinance_fallback=(live_price_client is None),
            now=fetch_now,
            stale_after_hours=effective_stale,
            delayed_after_minutes=cfg.delayed_after_minutes,
        )
    except PriceFetchError as exc:
        raise LiveModeFetchError(
            f"RunMode.LIVE price fetch failed (no fixture fallback permitted): {exc}"
        ) from exc

    live_evidences: list[EvidenceRecord] = []
    warnings: list[str] = []

    for asset in cfg.watchlist.equities:
        try:
            anns = fetch_live_nse_announcements(
                asset.symbol,
                settings=cfg,
                max_items=3,
                client=live_filing_client,
                now=fetch_now,
                stale_after_hours=effective_stale,
            )
            live_evidences.extend(anns)
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"Live NSE announcements unavailable for {asset.symbol}: {exc}")

    target_rbi_urls = rbi_urls if rbi_urls is not None else list(cfg.live_rbi_urls)
    for url in target_rbi_urls:
        try:
            rbi_rec = fetch_rbi_press_release(
                url,
                settings=cfg,
                client=live_macro_client,
                now=fetch_now,
                stale_after_hours=effective_stale,
            )
            live_evidences.append(rbi_rec)
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"Live RBI macro release unavailable ({url}): {exc}")

    deduped = deduplicate_evidence_records(live_evidences)
    warnings.extend(_collect_freshness_warnings(prices, deduped))
    snapshot_ids = {snap.snapshot_id for snap in prices.values()}
    snapshot_id = next(iter(snapshot_ids)) if snapshot_ids else f"snap-live-{fetch_now.strftime('%Y%m%dT%H%M%SZ')}"

    if cache is not None:
        cache.save_snapshot(
            snapshot_id=snapshot_id,
            mode=RunMode.LIVE,
            prices=prices,
            evidences=deduped,
            facts=[],
            warnings=warnings,
            saved_at=fetch_now,
        )

    return MarketContext(
        mode=RunMode.LIVE,
        snapshot_id=snapshot_id,
        as_of=fetch_now,
        prices=prices,
        evidences=deduped,
        facts=[],
        warnings=list(dict.fromkeys(warnings)),
        replay_metadata=None,
    )
