"""Price snapshot models, offline fixture loader, and Yahoo Finance live fetcher."""

from __future__ import annotations

import json
import time
from datetime import date, datetime, time as dt_time, timezone
from typing import Any, Optional
from zoneinfo import ZoneInfo

import httpx
from pydantic import Field, model_validator

from signal_desk.config import DeskSettings, get_settings
from signal_desk.models import DeskModel, FreshnessStatus, WatchlistConfig

IST = ZoneInfo("Asia/Kolkata")
YAHOO_CHART_BASE_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
YAHOO_FINANCE_RESEARCH_NOTE = (
    "Yahoo Finance unofficial chart API is for personal/educational research only; "
    "quotes may be delayed."
)


class PriceFetchError(RuntimeError):
    """Raised when live price retrieval fails without falling back to fixtures."""


class PriceSnapshot(DeskModel):
    """Aligned daily price series and freshness metadata for a tracked equity or benchmark."""

    symbol: str = Field(min_length=1)
    market_ticker: str = Field(min_length=1)
    dates: list[date] = Field(min_length=1)
    closes: list[float] = Field(min_length=1)
    opens: list[float] = Field(default_factory=list)
    highs: list[float] = Field(default_factory=list)
    lows: list[float] = Field(default_factory=list)
    volumes: list[int] = Field(default_factory=list)
    currency: str = Field(default="INR", min_length=1)
    timezone: str = Field(default="Asia/Kolkata", min_length=1)
    source: str = Field(min_length=1)
    quote_timestamp: datetime
    freshness_status: FreshnessStatus = FreshnessStatus.FRESH
    snapshot_id: str = Field(min_length=1)
    is_delayed: bool = False
    delay_note: Optional[str] = None
    is_synthetic: bool = False

    @model_validator(mode="after")
    def _validate_series_alignment(self) -> PriceSnapshot:
        n = len(self.dates)
        if len(self.closes) != n:
            raise ValueError(f"dates ({n}) and closes ({len(self.closes)}) length mismatch")
        for field_name in ("opens", "highs", "lows", "volumes"):
            series = getattr(self, field_name)
            if series and len(series) != n:
                raise ValueError(f"{field_name} ({len(series)}) does not match dates ({n})")
        if self.dates != sorted(self.dates):
            raise ValueError("dates must be sorted in ascending order")
        return self

    @property
    def latest_date(self) -> date:
        """Return the most recent trading session date in the snapshot."""
        return self.dates[-1]

    @property
    def latest_close(self) -> float:
        """Return the most recent close price in the snapshot."""
        return self.closes[-1]


def _ensure_utc(ts: datetime) -> datetime:
    if ts.tzinfo is None:
        return ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc)


def classify_price_freshness(
    quote_timestamp: datetime,
    *,
    now: Optional[datetime] = None,
    delayed_after_minutes: float = 20.0,
    stale_after_hours: float = 72.0,
) -> tuple[FreshnessStatus, bool, Optional[str]]:
    """Classify snapshot age into FRESH, DELAYED, or STALE."""
    ref_now = _ensure_utc(now or datetime.now(timezone.utc))
    q_ts = _ensure_utc(quote_timestamp)
    age_seconds = max(0.0, (ref_now - q_ts).total_seconds())
    age_hours = age_seconds / 3600.0
    age_minutes = age_seconds / 60.0

    if age_hours > stale_after_hours:
        return (
            FreshnessStatus.STALE,
            True,
            f"Snapshot is stale ({age_hours:.1f}h old; threshold {stale_after_hours:.1f}h).",
        )
    if age_minutes > delayed_after_minutes:
        return (
            FreshnessStatus.DELAYED,
            True,
            f"Quote is delayed ({age_minutes:.0f}m old). {YAHOO_FINANCE_RESEARCH_NOTE}",
        )
    return (FreshnessStatus.FRESH, False, YAHOO_FINANCE_RESEARCH_NOTE)


def apply_freshness_status(
    snapshot: PriceSnapshot,
    *,
    now: Optional[datetime] = None,
    delayed_after_minutes: float = 20.0,
    stale_after_hours: float = 72.0,
) -> PriceSnapshot:
    """Return a copy of PriceSnapshot with updated freshness_status, is_delayed, and delay_note."""
    status, is_delayed, note = classify_price_freshness(
        snapshot.quote_timestamp,
        now=now,
        delayed_after_minutes=delayed_after_minutes,
        stale_after_hours=stale_after_hours,
    )
    return snapshot.model_copy(
        update={
            "freshness_status": status,
            "is_delayed": is_delayed,
            "delay_note": note,
        }
    )


def load_fixture_prices(
    settings: Optional[DeskSettings] = None,
    *,
    now: Optional[datetime] = None,
    stale_after_hours: Optional[float] = None,
    delayed_after_minutes: Optional[float] = None,
) -> dict[str, PriceSnapshot]:
    """Load curated offline price series from data/fixtures/prices.json."""
    cfg = settings or get_settings()
    effective_stale = stale_after_hours if stale_after_hours is not None else cfg.stale_after_hours
    effective_delayed = (
        delayed_after_minutes if delayed_after_minutes is not None else cfg.delayed_after_minutes
    )
    prices_path = cfg.resolve_path(cfg.fixture_dir) / "prices.json"
    if not prices_path.exists():
        raise FileNotFoundError(f"Price fixture file not found: {prices_path}")

    raw = json.loads(prices_path.read_text(encoding="utf-8"))
    raw_series: dict[str, Any] = raw.get("series", {})
    snapshots: dict[str, PriceSnapshot] = {}

    for symbol, item in raw_series.items():
        snap = PriceSnapshot.model_validate(item)
        if now is not None:
            snap = apply_freshness_status(
                snap,
                now=now,
                delayed_after_minutes=effective_delayed,
                stale_after_hours=effective_stale,
            )
        else:
            status, is_delayed, note = classify_price_freshness(
                snap.quote_timestamp,
                delayed_after_minutes=effective_delayed,
                stale_after_hours=effective_stale,
            )
            if status == FreshnessStatus.STALE:
                snap = snap.model_copy(
                    update={
                        "freshness_status": status,
                        "is_delayed": is_delayed,
                        "delay_note": note,
                    }
                )
        snapshots[symbol] = snap

    _assert_aligned_dates(snapshots)
    return snapshots


def _assert_aligned_dates(snapshots: dict[str, PriceSnapshot]) -> None:
    if not snapshots:
        return
    iterator = iter(snapshots.values())
    first = next(iterator)
    ref_dates = first.dates
    for snap in iterator:
        if snap.dates != ref_dates:
            raise ValueError(
                f"PriceSnapshot date mismatch for {snap.symbol}: "
                f"{len(snap.dates)} dates vs {first.symbol} {len(ref_dates)} dates"
            )


def _align_snapshots_to_common_dates(
    snapshots: dict[str, PriceSnapshot],
) -> dict[str, PriceSnapshot]:
    if len(snapshots) <= 1:
        return snapshots
    common_dates = sorted(set.intersection(*(set(s.dates) for s in snapshots.values())))
    if not common_dates:
        raise PriceFetchError("No common trading dates across fetched watchlist assets.")

    aligned: dict[str, PriceSnapshot] = {}
    for symbol, snap in snapshots.items():
        if snap.dates == common_dates:
            aligned[symbol] = snap
            continue
        idx_map = {d: i for i, d in enumerate(snap.dates)}
        indices = [idx_map[d] for d in common_dates]
        aligned[symbol] = snap.model_copy(
            update={
                "dates": [snap.dates[i] for i in indices],
                "closes": [snap.closes[i] for i in indices],
                "opens": [snap.opens[i] for i in indices] if snap.opens else [],
                "highs": [snap.highs[i] for i in indices] if snap.highs else [],
                "lows": [snap.lows[i] for i in indices] if snap.lows else [],
                "volumes": [snap.volumes[i] for i in indices] if snap.volumes else [],
            }
        )
    return aligned


def _parse_yahoo_chart_payload(
    payload: dict[str, Any],
    *,
    symbol: str,
    market_ticker: str,
    snapshot_id: str,
    now: Optional[datetime],
    stale_after_hours: float,
    delayed_after_minutes: float = 20.0,
) -> PriceSnapshot:
    results = (payload.get("chart") or {}).get("result") or []
    if not results:
        raise PriceFetchError(f"Empty Yahoo chart result for {market_ticker}")
    chart = results[0]
    meta = chart.get("meta") or {}
    timestamps = chart.get("timestamp") or []
    indicators = chart.get("indicators") or {}
    quotes = (indicators.get("quote") or [{}])[0]
    adj_list = indicators.get("adjclose") or []
    adj_closes_raw = (adj_list[0].get("adjclose") if adj_list and isinstance(adj_list[0], dict) else None) or []
    closes_raw = quotes.get("close") or []
    opens_raw = quotes.get("open") or []
    highs_raw = quotes.get("high") or []
    lows_raw = quotes.get("low") or []
    volumes_raw = quotes.get("volume") or []

    tz_name = meta.get("exchangeTimezoneName") or "Asia/Kolkata"
    tz = ZoneInfo(tz_name)
    by_date: dict[date, tuple[float, float, float, float, int]] = {}

    for idx, ts in enumerate(timestamps):
        raw_close = closes_raw[idx] if idx < len(closes_raw) else None
        adj_close = adj_closes_raw[idx] if idx < len(adj_closes_raw) else None
        close_val = adj_close if adj_close is not None else raw_close
        if close_val is None:
            continue
        open_val = opens_raw[idx] if idx < len(opens_raw) and opens_raw[idx] is not None else close_val
        high_val = highs_raw[idx] if idx < len(highs_raw) and highs_raw[idx] is not None else close_val
        low_val = lows_raw[idx] if idx < len(lows_raw) and lows_raw[idx] is not None else close_val
        vol_val = volumes_raw[idx] if idx < len(volumes_raw) and volumes_raw[idx] is not None else 0
        session_date = datetime.fromtimestamp(int(ts), tz=tz).date()
        by_date[session_date] = (
            round(float(close_val), 4),
            round(float(open_val), 4),
            round(float(high_val), 4),
            round(float(low_val), 4),
            int(vol_val),
        )

    if not by_date:
        raise PriceFetchError(f"No valid OHLCV bars returned for {market_ticker}")

    sorted_dates = sorted(by_date.keys())
    reg_time = meta.get("regularMarketTime") or timestamps[-1]
    quote_ts = datetime.fromtimestamp(int(reg_time), tz=timezone.utc)
    status, is_delayed, note = classify_price_freshness(
        quote_ts,
        now=now,
        delayed_after_minutes=delayed_after_minutes,
        stale_after_hours=stale_after_hours,
    )

    return PriceSnapshot(
        symbol=symbol,
        market_ticker=market_ticker,
        dates=sorted_dates,
        closes=[by_date[d][0] for d in sorted_dates],
        opens=[by_date[d][1] for d in sorted_dates],
        highs=[by_date[d][2] for d in sorted_dates],
        lows=[by_date[d][3] for d in sorted_dates],
        volumes=[by_date[d][4] for d in sorted_dates],
        currency=meta.get("currency") or "INR",
        timezone=tz_name,
        source=f"Yahoo Finance Chart API ({YAHOO_FINANCE_RESEARCH_NOTE})",
        quote_timestamp=quote_ts,
        freshness_status=status,
        snapshot_id=snapshot_id,
        is_delayed=is_delayed,
        delay_note=note,
        is_synthetic=False,
    )


def _fetch_via_yfinance(
    market_ticker: str,
    *,
    symbol: str,
    snapshot_id: str,
    range_str: str,
    interval: str,
    now: Optional[datetime],
    stale_after_hours: float,
    delayed_after_minutes: float = 20.0,
) -> PriceSnapshot:
    try:
        import yfinance as yf
    except ImportError as exc:
        raise PriceFetchError("yfinance fallback is unavailable") from exc

    ticker = yf.Ticker(market_ticker)
    hist = ticker.history(period=range_str, interval=interval, auto_adjust=True)
    if hist is None or hist.empty:
        raise PriceFetchError(f"yfinance returned empty history for {market_ticker}")

    dates: list[date] = []
    closes: list[float] = []
    opens: list[float] = []
    highs: list[float] = []
    lows: list[float] = []
    volumes: list[int] = []
    last_bar_ts: Optional[datetime] = None

    for idx, row in hist.iterrows():
        close_val = row.get("Close")
        if close_val is None or close_val != close_val:
            continue
        session_date = idx.tz_convert(IST).date() if getattr(idx, "tzinfo", None) else idx.date()
        dates.append(session_date)
        closes.append(round(float(close_val), 4))
        opens.append(round(float(row.get("Open", close_val)), 4))
        highs.append(round(float(row.get("High", close_val)), 4))
        lows.append(round(float(row.get("Low", close_val)), 4))
        volumes.append(int(row.get("Volume", 0) or 0))
        if hasattr(idx, "to_pydatetime"):
            last_bar_ts = _ensure_utc(idx.to_pydatetime())
        elif isinstance(idx, datetime):
            last_bar_ts = _ensure_utc(idx)

    if not dates:
        raise PriceFetchError(f"yfinance returned zero non-null closes for {market_ticker}")

    quote_ts = last_bar_ts or _ensure_utc(datetime.combine(dates[-1], dt_time(15, 30), tzinfo=IST))
    status, is_delayed, note = classify_price_freshness(
        quote_ts,
        now=now,
        delayed_after_minutes=delayed_after_minutes,
        stale_after_hours=stale_after_hours,
    )
    return PriceSnapshot(
        symbol=symbol,
        market_ticker=market_ticker,
        dates=dates,
        closes=closes,
        opens=opens,
        highs=highs,
        lows=lows,
        volumes=volumes,
        currency="INR",
        timezone="Asia/Kolkata",
        source=f"yfinance fallback ({YAHOO_FINANCE_RESEARCH_NOTE})",
        quote_timestamp=quote_ts,
        freshness_status=status,
        snapshot_id=snapshot_id,
        is_delayed=is_delayed,
        delay_note=note,
        is_synthetic=False,
    )


def fetch_live_prices(
    watchlist: Optional[WatchlistConfig] = None,
    *,
    settings: Optional[DeskSettings] = None,
    range_str: str = "6mo",
    interval: str = "1d",
    timeout_s: Optional[float] = None,
    max_retries: int = 2,
    client: Optional[httpx.Client] = None,
    use_yfinance_fallback: bool = True,
    now: Optional[datetime] = None,
    stale_after_hours: Optional[float] = None,
    delayed_after_minutes: Optional[float] = None,
) -> dict[str, PriceSnapshot]:
    """Fetch live daily price series from Yahoo Finance with bounded retries and strict live isolation."""
    cfg = settings or get_settings()
    wl = watchlist or cfg.watchlist
    effective_timeout = timeout_s if timeout_s is not None else cfg.http_timeout_s
    effective_stale = stale_after_hours if stale_after_hours is not None else cfg.stale_after_hours
    effective_delayed = (
        delayed_after_minutes if delayed_after_minutes is not None else cfg.delayed_after_minutes
    )
    fetch_now = _ensure_utc(now or datetime.now(timezone.utc))
    snapshot_id = f"snap-live-{fetch_now.strftime('%Y%m%dT%H%M%SZ')}"

    headers = {"User-Agent": f"Mozilla/5.0 ({cfg.user_agent})"}
    owns_client = client is None
    http_client = client or httpx.Client(headers=headers, timeout=effective_timeout)
    snapshots: dict[str, PriceSnapshot] = {}

    try:
        for asset in wl.all_assets:
            url = YAHOO_CHART_BASE_URL.format(ticker=asset.market_ticker)
            last_exc: Optional[Exception] = None
            fetched_snap: Optional[PriceSnapshot] = None

            for attempt in range(max_retries + 1):
                try:
                    resp = http_client.get(
                        url,
                        params={"range": range_str, "interval": interval},
                        headers=headers,
                        timeout=effective_timeout,
                    )
                    resp.raise_for_status()
                    fetched_snap = _parse_yahoo_chart_payload(
                        resp.json(),
                        symbol=asset.symbol,
                        market_ticker=asset.market_ticker,
                        snapshot_id=snapshot_id,
                        now=fetch_now,
                        stale_after_hours=effective_stale,
                        delayed_after_minutes=effective_delayed,
                    )
                    break
                except (httpx.HTTPError, ValueError, KeyError, PriceFetchError) as exc:
                    last_exc = exc
                    if attempt < max_retries:
                        time.sleep(0.1 * (attempt + 1))

            if fetched_snap is None and use_yfinance_fallback:
                try:
                    fetched_snap = _fetch_via_yfinance(
                        asset.market_ticker,
                        symbol=asset.symbol,
                        snapshot_id=snapshot_id,
                        range_str=range_str,
                        interval=interval,
                        now=fetch_now,
                        stale_after_hours=effective_stale,
                        delayed_after_minutes=effective_delayed,
                    )
                except Exception as yf_exc:  # noqa: BLE001
                    last_exc = yf_exc

            if fetched_snap is None:
                raise PriceFetchError(
                    f"Failed to fetch live prices for {asset.market_ticker}: {last_exc}"
                ) from last_exc

            snapshots[asset.symbol] = fetched_snap
    finally:
        if owns_client:
            http_client.close()

    return _align_snapshots_to_common_dates(snapshots)
