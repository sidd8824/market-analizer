"""Unit tests for data adapters, offline fixtures, snapshot cache, and trust bounds."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest

from signal_desk.adapters import (
    LiveModeFetchError,
    PayloadBoundsError,
    PriceSnapshot,
    SnapshotCache,
    SnapshotModeMismatchError,
    UntrustedSourceError,
    YAHOO_FINANCE_RESEARCH_NOTE,
    classify_price_freshness,
    count_unique_sources,
    deduplicate_evidence_records,
    extract_pdf_text_safe,
    fetch_live_nse_announcements,
    fetch_live_prices,
    fetch_rbi_press_release,
    is_allowlisted_url,
    load_fixture_filings,
    load_fixture_macro,
    load_fixture_news,
    load_fixture_prices,
    load_market_context,
    load_market_shock_presets,
    load_replay_metadata,
)
from signal_desk.config import DeskSettings
from signal_desk.models import (
    EvidenceRecord,
    FreshnessStatus,
    RunMode,
    SourceType,
    VerificationStatus,
)


def _build_minimal_pdf(pages_text: list[str]) -> bytes:
    """Build a valid multi-page uncompressed PDF for isolated pypdf boundary tests."""
    objects: list[bytes] = []
    # 1: Catalog, 2: Pages, 3: Font
    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")

    page_obj_nums: list[int] = []
    content_obj_nums: list[int] = []
    next_id = 4
    for _ in pages_text:
        page_obj_nums.append(next_id)
        content_obj_nums.append(next_id + 1)
        next_id += 2

    kids_str = " ".join(f"{pid} 0 R" for pid in page_obj_nums)
    objects.append(
        f"2 0 obj\n<< /Type /Pages /Kids [{kids_str}] /Count {len(pages_text)} >>\nendobj\n".encode(
            "ascii"
        )
    )
    objects.append(
        b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
    )

    for idx, text in enumerate(pages_text):
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
        pid = page_obj_nums[idx]
        cid = content_obj_nums[idx]
        objects.append(
            (
                f"{pid} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 3 0 R >> >> /Contents {cid} 0 R >>\nendobj\n"
            ).encode("ascii")
        )
        objects.append(
            (
                f"{cid} 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("ascii")
                + stream
                + b"\nendstream\nendobj\n"
            )
        )

    header = b"%PDF-1.4\n"
    body = bytearray(header)
    offsets = [0]
    for obj in objects:
        offsets.append(len(body))
        body.extend(obj)

    xref_pos = len(body)
    body.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    body.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        body.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    body.extend(
        (
            f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(body)


def test_fixture_prices_126_sessions_aligned() -> None:
    settings = DeskSettings()
    prices = load_fixture_prices(
        settings,
        now=datetime(2026, 12, 10, 5, 50, tzinfo=timezone.utc),
    )
    assert set(prices.keys()) == {"^NSEI", "TCS", "INFY", "HDFCBANK"}

    ref_dates = prices["^NSEI"].dates
    assert len(ref_dates) == 126
    assert ref_dates[0] == date(2026, 6, 10)
    assert ref_dates[-1] == date(2026, 12, 10)

    for symbol, snap in prices.items():
        assert isinstance(snap, PriceSnapshot)
        assert len(snap.dates) == 126
        assert len(snap.closes) == 126
        assert len(snap.opens) == 126
        assert len(snap.highs) == 126
        assert len(snap.lows) == 126
        assert len(snap.volumes) == 126
        assert snap.dates == ref_dates
        assert snap.currency == "INR"
        assert snap.timezone == "Asia/Kolkata"
        assert snap.is_synthetic is False
        assert snap.freshness_status == FreshnessStatus.FRESH
        assert all(c > 0 for c in snap.closes)


def test_fixture_filings_macro_news_presets_and_replay() -> None:
    settings = DeskSettings()
    filings, filing_facts = load_fixture_filings(settings)
    macro_evs, macro_facts = load_fixture_macro(settings)
    news_evs = load_fixture_news(settings)
    presets = load_market_shock_presets(settings)
    replay_meta = load_replay_metadata(settings)

    assert len(macro_evs) == 1
    assert macro_evs[0].evidence_id == "ev-rbi-mpc-2026-12-04"
    assert len(macro_facts) == 7

    assert len(filings) >= 8
    assert {f.symbol for f in filings} == {"TCS", "INFY", "HDFCBANK"}
    assert len(filing_facts) >= 17

    all_evs = [*macro_evs, *filings, *news_evs]
    assert all(ev.is_synthetic is False for ev in all_evs)
    ev_ids = {ev.evidence_id for ev in all_evs}
    assert all(fact.evidence_id in ev_ids for fact in [*macro_facts, *filing_facts])

    # Verify the 4 Market Shock presets and synthetic flag rules
    assert [p.preset_id for p in presets] == [
        "preset_verified_rbi_mpc",
        "preset_uncorroborated_allegation",
        "preset_prompt_injection",
        "preset_duplicate_headline",
    ]
    by_id = {p.preset_id: p for p in presets}
    assert by_id["preset_verified_rbi_mpc"].is_synthetic is False
    assert by_id["preset_uncorroborated_allegation"].is_synthetic is True
    assert by_id["preset_prompt_injection"].is_synthetic is True
    assert by_id["preset_duplicate_headline"].is_synthetic is False

    assert replay_meta["mode"] == "replay"
    assert replay_meta["snapshot_id"] == "snap-fixture-20261210-126d"


def test_news_syndicated_deduplication_single_counting() -> None:
    news_evs = load_fixture_news()
    assert len(news_evs) == 4
    by_id = {ev.evidence_id: ev for ev in news_evs}

    wire_1 = by_id["ev-news-infy-titan-wire-1"]
    wire_2 = by_id["ev-news-infy-titan-wire-2"]
    tcs_news = by_id["ev-news-tcs-bis-2026-12-09"]
    hdfc_news = by_id["ev-news-hdfcbank-rbi-rate-2026-12-05"]

    assert wire_1.dedup_group_id is not None
    assert wire_1.dedup_group_id == wire_2.dedup_group_id
    assert tcs_news.dedup_group_id != wire_1.dedup_group_id
    assert hdfc_news.dedup_group_id != wire_1.dedup_group_id
    assert count_unique_sources(news_evs) == 3

    # Verify arbitrary near-duplicate pairs also collapse cleanly
    rec_a = EvidenceRecord(
        evidence_id="ev-dup-a",
        publisher="Wire A",
        source_type=SourceType.NEWS,
        symbol="TCS",
        canonical_url="https://www.tcs.com/news-a",
        title="TCS launches DigiBOLT AI platform for Indian standards portal",
        excerpt="TCS will modernize the BIS Manakonline portal on DigiBOLT.",
        verification_status=VerificationStatus.VERIFIED,
    )
    rec_b = EvidenceRecord(
        evidence_id="ev-dup-b",
        publisher="Wire B",
        source_type=SourceType.NEWS,
        symbol="TCS",
        canonical_url="https://nsearchives.nseindia.in/news-b",
        title="BREAKING: TCS launches DigiBOLT AI platform for Indian standards portal!",
        excerpt="TCS will modernize the BIS Manakonline portal on DigiBOLT.",
        verification_status=VerificationStatus.VERIFIED,
    )
    deduped = deduplicate_evidence_records([rec_a, rec_b])
    assert deduped[0].dedup_group_id == deduped[1].dedup_group_id


def test_allowlist_and_bounded_pdf_extraction() -> None:
    assert is_allowlisted_url("https://www.rbi.org.in/scripts/bs_pressreleasedisplay.aspx?prid=64116")
    assert is_allowlisted_url("https://nsearchives.nseindia.in/corporate/sample.pdf")
    assert is_allowlisted_url("https://www.sec.gov/Archives/edgar/data/1144967/doc.htm")

    assert not is_allowlisted_url("http://www.rbi.org.in/scripts/bs_pressreleasedisplay.aspx")
    assert not is_allowlisted_url("https://evil-rbi.org.in.attacker.example/doc.pdf")
    assert not is_allowlisted_url("https://user:pass@www.rbi.org.in/doc.pdf")
    assert not is_allowlisted_url("https://rumor-blog.example.invalid/doc.pdf")

    pdf_bytes = _build_minimal_pdf(
        [
            "Page one verified financial summary",
            "Page two EBITDA margin details",
            "Page three should be truncated by max_pages=2",
        ]
    )
    extracted = extract_pdf_text_safe(pdf_bytes, max_bytes=50_000, max_pages=2)
    assert "Page one verified financial summary" in extracted
    assert "Page two EBITDA margin details" in extracted
    assert "Page three should be truncated" not in extracted

    with pytest.raises(PayloadBoundsError, match="max_bytes"):
        extract_pdf_text_safe(pdf_bytes, max_bytes=100, max_pages=2)

    with pytest.raises(UntrustedSourceError, match="allowlist"):
        extract_pdf_text_safe("https://untrusted.example.com/filing.pdf")


def test_redirect_allowlist_bypass_blocked() -> None:
    pdf_bytes = _build_minimal_pdf(["Redirected allowlisted PDF page"])

    def pdf_redirect_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/redirect-evil.pdf":
            return httpx.Response(
                302,
                headers={"Location": "https://evil.example.com/payload.pdf"},
                request=request,
            )
        if request.url.path == "/redirect-http.pdf":
            return httpx.Response(
                302,
                headers={"Location": "http://nsearchives.nseindia.in/corporate/downgrade.pdf"},
                request=request,
            )
        if request.url.path == "/redirect-ok.pdf":
            return httpx.Response(
                302,
                headers={"Location": "https://nsearchives.nseindia.in/corporate/final.pdf"},
                request=request,
            )
        if request.url.path == "/corporate/final.pdf":
            return httpx.Response(200, content=pdf_bytes, request=request)
        pytest.fail(f"Unexpected request to untrusted redirect target: {request.url}")

    with httpx.Client(transport=httpx.MockTransport(pdf_redirect_handler), follow_redirects=True) as client:
        with pytest.raises(UntrustedSourceError, match="Redirect target"):
            extract_pdf_text_safe(
                "https://nsearchives.nseindia.in/redirect-evil.pdf",
                client=client,
            )
        with pytest.raises(UntrustedSourceError, match="Redirect target"):
            extract_pdf_text_safe(
                "https://nsearchives.nseindia.in/redirect-http.pdf",
                client=client,
            )
        ok_text = extract_pdf_text_safe(
            "https://nsearchives.nseindia.in/redirect-ok.pdf",
            client=client,
        )
        assert "Redirected allowlisted PDF page" in ok_text

    def rbi_redirect_handler(request: httpx.Request) -> httpx.Response:
        if "evil" in str(request.url):
            return httpx.Response(
                302,
                headers={"Location": "https://attacker.example.com/fake-rbi"},
                request=request,
            )
        if "hop1" in str(request.url):
            return httpx.Response(
                302,
                headers={"Location": "https://www.rbi.org.in/scripts/bs_pressreleasedisplay.aspx?prid=64116"},
                request=request,
            )
        if "prid=64116" in str(request.url):
            return httpx.Response(
                200,
                text="<html><body><h1>MPC Release</h1><p>Date : Dec 04, 2026</p><p>Press Release: 2026-2027/1638</p></body></html>",
                request=request,
            )
        pytest.fail(f"Unexpected request to untrusted RBI redirect target: {request.url}")

    with httpx.Client(transport=httpx.MockTransport(rbi_redirect_handler), follow_redirects=True) as client:
        with pytest.raises(UntrustedSourceError, match="Redirect target"):
            fetch_rbi_press_release(
                "https://www.rbi.org.in/scripts/evil",
                client=client,
            )
        rec = fetch_rbi_press_release(
            "https://www.rbi.org.in/scripts/hop1",
            client=client,
        )
        assert rec.evidence_id == "ev-live-rbi-64116"


def test_stale_snapshot_flagging_and_cache_isolation(tmp_path: Path) -> None:
    settings = DeskSettings(cache_dir=tmp_path / "cache")
    fresh_time = datetime(2026, 12, 10, 5, 50, tzinfo=timezone.utc)
    delayed_time = fresh_time + timedelta(minutes=45)
    stale_time = fresh_time + timedelta(hours=96)

    status_f, is_del_f, _ = classify_price_freshness(fresh_time, now=fresh_time)
    status_d, is_del_d, _ = classify_price_freshness(fresh_time, now=delayed_time)
    status_s, is_del_s, note_s = classify_price_freshness(fresh_time, now=stale_time)
    assert (status_f, is_del_f) == (FreshnessStatus.FRESH, False)
    assert (status_d, is_del_d) == (FreshnessStatus.DELAYED, True)
    assert (status_s, is_del_s) == (FreshnessStatus.STALE, True)
    assert note_s is not None and "stale" in note_s.lower()

    # Context loaded well after snapshot timestamp flags STALE warnings
    stale_ctx = load_market_context(settings, mode=RunMode.FIXTURE, now=stale_time)
    assert all(s.freshness_status == FreshnessStatus.STALE for s in stale_ctx.prices.values())
    assert any("STALE" in w for w in stale_ctx.warnings)

    # SnapshotCache enforces strict RunMode isolation
    cache = SnapshotCache(settings=settings)
    cache.save_snapshot(
        snapshot_id=stale_ctx.snapshot_id,
        mode=RunMode.FIXTURE,
        prices=stale_ctx.prices,
        evidences=stale_ctx.evidences,
        facts=stale_ctx.facts,
        saved_at=fresh_time,
    )

    with pytest.raises(SnapshotModeMismatchError, match="belongs to mode=fixture"):
        cache.load_snapshot(stale_ctx.snapshot_id, RunMode.LIVE)

    loaded_stale = cache.load_snapshot(
        stale_ctx.snapshot_id,
        RunMode.FIXTURE,
        now=stale_time,
    )
    assert any("stale" in w.lower() for w in loaded_stale.warnings)
    assert all(p.freshness_status == FreshnessStatus.STALE for p in loaded_stale.prices.values())


def test_live_vs_fixture_strict_isolation_and_mocked_live_adapters(tmp_path: Path) -> None:
    settings = DeskSettings(cache_dir=tmp_path / "cache")

    # 1. Failing live transport MUST raise LiveModeFetchError and NEVER fall back to fixtures
    def failing_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="Upstream unavailable", request=request)

    with httpx.Client(transport=httpx.MockTransport(failing_handler)) as fail_client:
        with pytest.raises(LiveModeFetchError, match="no fixture fallback permitted"):
            load_market_context(
                settings,
                mode=RunMode.LIVE,
                live_price_client=fail_client,
            )

    # 2. Successful mocked live clients load ONLY live data (never fixture evidence/snapshot IDs)
    now_ts = int(datetime(2026, 12, 10, 6, 0, tzinfo=timezone.utc).timestamp())
    mock_dates_ts = [now_ts - 86400 * i for i in reversed(range(5))]

    def price_handler(request: httpx.Request) -> httpx.Response:
        payload = {
            "chart": {
                "result": [
                    {
                        "meta": {
                            "currency": "INR",
                            "exchangeTimezoneName": "Asia/Kolkata",
                            "regularMarketTime": now_ts,
                        },
                        "timestamp": mock_dates_ts,
                        "indicators": {
                            "quote": [
                                {
                                    "open": [100.0, 101.0, 102.0, 103.0, 104.0],
                                    "high": [101.0, 102.0, 103.0, 104.0, 105.0],
                                    "low": [99.0, 100.0, 101.0, 102.0, 103.0],
                                    "close": [100.5, 101.5, 102.5, 103.5, 104.5],
                                    "volume": [1000, 1100, 1200, 1300, 1400],
                                }
                            ]
                        },
                    }
                ]
            }
        }
        return httpx.Response(200, json=payload, request=request)

    def filing_handler(request: httpx.Request) -> httpx.Response:
        if "corporate-announcements" in str(request.url):
            symbol = request.url.params.get("symbol", "TCS")
            return httpx.Response(
                200,
                json=[
                    {
                        "seq_id": "9001",
                        "symbol": symbol,
                        "sm_name": f"{symbol} Limited",
                        "smIndustry": "Test Sector",
                        "desc": "Updates",
                        "attchmntText": f"{symbol} live exchange update",
                        "attchmntFile": f"https://nsearchives.nseindia.in/corporate/{symbol}_live.pdf",
                        "an_dt": "10-Dec-2026 09:30:00",
                    }
                ],
                request=request,
            )
        return httpx.Response(200, text="ok", request=request)

    def rbi_handler(request: httpx.Request) -> httpx.Response:
        html = (
            "<html><body><h1>Monetary Policy Statement</h1>"
            "<p>Date : Dec 04, 2026</p>"
            "<p>Press Release: 2026-2027/1638 MPC kept repo rate at 6.00 per cent.</p>"
            "</body></html>"
        )
        return httpx.Response(200, text=html, request=request)

    cache = SnapshotCache(settings=settings)
    with (
        httpx.Client(transport=httpx.MockTransport(price_handler)) as p_client,
        httpx.Client(transport=httpx.MockTransport(filing_handler)) as f_client,
        httpx.Client(transport=httpx.MockTransport(rbi_handler)) as m_client,
    ):
        live_ctx = load_market_context(
            settings,
            mode=RunMode.LIVE,
            cache=cache,
            now=datetime(2026, 12, 10, 6, 5, tzinfo=timezone.utc),
            live_price_client=p_client,
            live_filing_client=f_client,
            live_macro_client=m_client,
        )

    assert live_ctx.mode == RunMode.LIVE
    assert live_ctx.snapshot_id.startswith("snap-live-")
    assert live_ctx.facts == []
    assert len(live_ctx.prices) == 4
    assert all(
        YAHOO_FINANCE_RESEARCH_NOTE in (s.delay_note or "")
        for s in live_ctx.prices.values()
    )
    ev_ids = {ev.evidence_id for ev in live_ctx.evidences}
    assert "ev-tcs-q2fy27-results" not in ev_ids
    assert "ev-live-rbi-64116" in ev_ids
    assert any(eid.startswith("ev-live-nse-tcs-") for eid in ev_ids)
    assert cache.list_snapshots(RunMode.LIVE) == [live_ctx.snapshot_id]
    assert cache.list_snapshots(RunMode.FIXTURE) == []

    # Direct RBI allowlist rejection test
    with pytest.raises(UntrustedSourceError, match="rbi.org.in"):
        fetch_rbi_press_release("https://not-rbi.example.com/prid=64116")

    # Direct fetch_live_prices & fetch_live_nse_announcements unit checks
    with httpx.Client(transport=httpx.MockTransport(price_handler)) as p_client:
        live_prices = fetch_live_prices(settings.watchlist, settings=settings, client=p_client)
        assert len(live_prices) == 4

    with httpx.Client(transport=httpx.MockTransport(filing_handler)) as f_client:
        anns = fetch_live_nse_announcements("TCS", settings=settings, client=f_client)
        assert len(anns) == 1
        assert anns[0].verification_status == VerificationStatus.VERIFIED

    # Replay mode verification
    replay_ctx = load_market_context(settings, mode=RunMode.REPLAY)
    assert replay_ctx.mode == RunMode.REPLAY
    assert replay_ctx.replay_metadata is not None
    assert replay_ctx.snapshot_id == replay_ctx.replay_metadata["snapshot_id"]
