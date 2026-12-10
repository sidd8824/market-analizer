"""Macroeconomic release adapters for curated fixtures and allowlisted RBI press releases."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from typing import Optional
from urllib.parse import parse_qs, urlparse

import httpx
from bs4 import BeautifulSoup

from signal_desk.adapters.filings import (
    UntrustedSourceError,
    is_allowlisted_url,
    safe_allowlisted_get,
    sanitize_extracted_text,
)
from signal_desk.config import DeskSettings, get_settings
from signal_desk.models import (
    EvidenceLocator,
    EvidenceRecord,
    FactItem,
    FreshnessStatus,
    SourceType,
    VerificationStatus,
)

RBI_ALLOWLIST: tuple[str, ...] = ("rbi.org.in",)
_PR_REF_RE = re.compile(r"Press Release:\s*([0-9]{4}-[0-9]{4}/[0-9]+)", re.IGNORECASE)
_DATE_RE = re.compile(r"Date\s*:\s*([A-Za-z]{3}\s+\d{1,2},\s+\d{4})")


def load_fixture_macro(
    settings: Optional[DeskSettings] = None,
) -> tuple[list[EvidenceRecord], list[FactItem]]:
    """Load curated macro EvidenceRecords and linked FactItems from fixtures."""
    cfg = settings or get_settings()
    fixture_dir = cfg.resolve_path(cfg.fixture_dir)
    evidences_path = fixture_dir / "evidences.json"
    facts_path = fixture_dir / "facts.json"

    raw_evidences = json.loads(evidences_path.read_text(encoding="utf-8"))
    macro_records = [
        EvidenceRecord.model_validate(item)
        for item in raw_evidences
        if item.get("source_type") == SourceType.MACRO_RELEASE.value
    ]
    macro_ids = {ev.evidence_id for ev in macro_records}

    raw_facts = json.loads(facts_path.read_text(encoding="utf-8"))
    facts = [
        FactItem.model_validate(item)
        for item in raw_facts
        if item.get("evidence_id") in macro_ids
    ]
    return macro_records, facts


def _extract_rbi_date(text: str) -> Optional[datetime]:
    match = _DATE_RE.search(text)
    if not match:
        return None
    try:
        parsed = datetime.strptime(match.group(1), "%b %d, %Y")
        return parsed.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def fetch_rbi_press_release(
    url: str,
    *,
    settings: Optional[DeskSettings] = None,
    timeout_s: Optional[float] = None,
    client: Optional[httpx.Client] = None,
) -> EvidenceRecord:
    """Fetch and parse an RBI press release strictly from allowlisted rbi.org.in."""
    if not is_allowlisted_url(url, RBI_ALLOWLIST):
        raise UntrustedSourceError(
            f"RBI macro adapter only allows HTTPS URLs on rbi.org.in; got: {url}"
        )

    cfg = settings or get_settings()
    effective_timeout = timeout_s if timeout_s is not None else cfg.http_timeout_s
    headers = {"User-Agent": f"Mozilla/5.0 ({cfg.user_agent})"}

    owns_client = client is None
    http_client = client or httpx.Client(headers=headers, timeout=effective_timeout, follow_redirects=False)
    try:
        resp = safe_allowlisted_get(
            url,
            allowlist=RBI_ALLOWLIST,
            headers=headers,
            timeout_s=effective_timeout,
            client=http_client,
        )
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()

        raw_text = sanitize_extracted_text(soup.get_text(" ", strip=True))
        if not raw_text:
            raise ValueError(f"Empty RBI press release page at {url}")

        title_tag = soup.find(["h1", "h2", "strong"])
        title = sanitize_extracted_text(title_tag.get_text(" ", strip=True)) if title_tag else None
        if not title or len(title) < 8:
            title = "Reserve Bank of India Press Release"

        pr_match = _PR_REF_RE.search(raw_text)
        pr_ref = pr_match.group(1) if pr_match else None
        published_at = _extract_rbi_date(raw_text)

        final_url = str(resp.url)
        parsed_qs = parse_qs(urlparse(final_url).query)
        prid = (parsed_qs.get("prid") or [""])[0]
        digest = hashlib.sha256(final_url.encode("utf-8")).hexdigest()[:8]
        ev_id = f"ev-live-rbi-{prid}" if prid else f"ev-live-rbi-{digest}"

        excerpt = raw_text[:1200]
        return EvidenceRecord(
            evidence_id=ev_id,
            publisher="Reserve Bank of India",
            source_type=SourceType.MACRO_RELEASE,
            symbol=None,
            scope="MACRO_IN",
            canonical_url=final_url,
            published_at=published_at,
            retrieved_at=datetime.now(timezone.utc),
            locator=EvidenceLocator(
                page=1,
                section="RBI Press Release",
                note=f"Press Release {pr_ref}" if pr_ref else f"prid={prid}" if prid else None,
            ),
            title=title[:200],
            excerpt=excerpt,
            verification_status=VerificationStatus.VERIFIED,
            freshness_status=FreshnessStatus.FRESH,
            reason_codes=["OFFICIAL_DOMAIN_RBI", "PRIMARY_MACRO_RELEASE"],
            is_synthetic=False,
        )
    finally:
        if owns_client:
            http_client.close()
