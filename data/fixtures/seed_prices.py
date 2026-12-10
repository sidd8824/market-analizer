"""Small seed helper to fetch and save the curated 126-session Yahoo Finance price fixture."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx

IST = ZoneInfo("Asia/Kolkata")
TICKERS = [
    ("^NSEI", "^NSEI"),
    ("TCS", "TCS.NS"),
    ("INFY", "INFY.NS"),
    ("HDFCBANK", "HDFCBANK.NS"),
]
SNAPSHOT_ID = "snap-fixture-20261210-126d"


def fetch_and_write_prices(output_path: Path) -> None:
    """Fetch 6-month daily OHLCV series from Yahoo Finance and write prices.json."""
    headers = {"User-Agent": "Mozilla/5.0 (PromptWaves-SignalDesk/0.1; research-educational)"}
    series: dict[str, dict] = {}
    reference_dates: list[str] | None = None

    with httpx.Client(headers=headers, timeout=15.0) as client:
        for symbol, market_ticker in TICKERS:
            url = (
                f"https://query1.finance.yahoo.com/v8/finance/chart/{market_ticker}"
                "?range=6mo&interval=1d"
            )
            resp = client.get(url)
            resp.raise_for_status()
            chart = resp.json()["chart"]["result"][0]
            meta = chart["meta"]
            timestamps = chart["timestamp"]
            quote = chart["indicators"]["quote"][0]

            dates: list[str] = []
            closes: list[float] = []
            opens: list[float] = []
            highs: list[float] = []
            lows: list[float] = []
            volumes: list[int] = []

            for i, ts in enumerate(timestamps):
                c = quote["close"][i]
                o = quote["open"][i]
                h = quote["high"][i]
                l = quote["low"][i]
                v = quote["volume"][i]
                if None in (c, o, h, l, v):
                    continue
                dates.append(datetime.fromtimestamp(ts, tz=IST).strftime("%Y-%m-%d"))
                closes.append(round(float(c), 4))
                opens.append(round(float(o), 4))
                highs.append(round(float(h), 4))
                lows.append(round(float(l), 4))
                volumes.append(int(v))

            if reference_dates is None:
                reference_dates = dates
            elif dates != reference_dates:
                raise ValueError(f"Date alignment mismatch for {symbol}: {len(dates)} vs {len(reference_dates)}")

            reg_time = int(meta.get("regularMarketTime") or timestamps[-1])
            quote_ts = datetime.fromtimestamp(reg_time, tz=timezone.utc).isoformat()

            series[symbol] = {
                "symbol": symbol,
                "market_ticker": market_ticker,
                "dates": dates,
                "closes": closes,
                "opens": opens,
                "highs": highs,
                "lows": lows,
                "volumes": volumes,
                "currency": meta.get("currency") or "INR",
                "timezone": meta.get("exchangeTimezoneName") or "Asia/Kolkata",
                "source": "Yahoo Finance chart API (curated offline snapshot; personal/educational research only)",
                "quote_timestamp": quote_ts,
                "freshness_status": "fresh",
                "snapshot_id": SNAPSHOT_ID,
                "is_delayed": False,
                "delay_note": "Yahoo Finance data is unofficial and for personal/educational research only.",
                "is_synthetic": False,
            }

    payload = {
        "snapshot_id": SNAPSHOT_ID,
        "mode": "fixture",
        "is_synthetic": False,
        "currency": "INR",
        "timezone": "Asia/Kolkata",
        "session_count": len(reference_dates or []),
        "date_range": f"{reference_dates[0]} to {reference_dates[-1]}" if reference_dates else "",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_note": "Curated 126-session NSE/NIFTY50 daily series from query1.finance.yahoo.com (personal/educational research only).",
        "series": series,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    fetch_and_write_prices(Path(__file__).resolve().parent / "prices.json")
