"""Filing adapters, domain allowlist enforcement, and bounded PDF text extraction."""

from __future__ import annotations

import io
import json
import re
from datetime import datetime, timezone
from typing import Any, Optional, Union
from urllib.parse import urljoin, urlparse

import httpx
from pypdf import PdfReader

from signal_desk.config import TRUSTED_PRIMARY_DOMAINS, DeskSettings, get_settings
from signal_desk.models import (
    EvidenceLocator,
    EvidenceRecord,
    FactItem,
    FreshnessStatus,
    SourceType,
    VerificationStatus,
)

NSE_HOME_URL = "https://www.nseindia.in/"
NSE_ANNOUNCEMENTS_URL = "https://www.nseindia.in/api/corporate-announcements"
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_ACTIVE_TAG_RE = re.compile(r"<\s*/?\s*(script|style|iframe|object|embed)[^>]*>", re.IGNORECASE)


class UntrustedSourceError(ValueError):
    """Raised when a URL fails strict HTTPS + domain allowlist verification."""


class PayloadBoundsError(ValueError):
    """Raised when a PDF payload exceeds strict byte bounds."""


def is_allowlisted_url(
    url: str,
    allowlist: tuple[str, ...] = TRUSTED_PRIMARY_DOMAINS,
) -> bool:
    """Return True only when url uses HTTPS and matches an allowlisted domain."""
    if not url or not isinstance(url, str):
        return False
    parsed = urlparse(url.strip())
    if parsed.scheme.lower() != "https":
        return False
    if parsed.username or parsed.password:
        return False
    hostname = (parsed.hostname or "").lower().rstrip(".")
    if not hostname:
        return False
    for domain in allowlist:
        clean_domain = domain.lower().lstrip(".")
        if hostname == clean_domain or hostname.endswith(f".{clean_domain}"):
            return True
    return False


def sanitize_extracted_text(text: str) -> str:
    """Strip control characters and active HTML tags from extracted text."""
    cleaned = _CONTROL_CHARS_RE.sub(" ", text)
    cleaned = _ACTIVE_TAG_RE.sub(" ", cleaned)
    return " ".join(cleaned.split())


def _resolve_allowlisted_redirect(
    current_url: str,
    location: str,
    allowlist: tuple[str, ...],
) -> str:
    next_url = urljoin(current_url, location)
    if not is_allowlisted_url(next_url, allowlist):
        raise UntrustedSourceError(
            f"Redirect target is not on trusted domain allowlist: {next_url}"
        )
    return next_url


def safe_allowlisted_get(
    url: str,
    *,
    allowlist: tuple[str, ...],
    headers: dict[str, str],
    timeout_s: float,
    client: httpx.Client,
    params: Optional[dict[str, Any]] = None,
    max_redirects: int = 5,
) -> httpx.Response:
    """Perform a GET verifying initial, every redirect hop, and final URL against allowlist."""
    current_url = url
    current_params = params
    for _ in range(max_redirects + 1):
        if not is_allowlisted_url(current_url, allowlist):
            raise UntrustedSourceError(
                f"URL is not on trusted domain allowlist: {current_url}"
            )
        resp = client.get(
            current_url,
            params=current_params,
            headers=headers,
            timeout=timeout_s,
            follow_redirects=False,
        )
        current_params = None
        if resp.is_redirect:
            location = resp.headers.get("location")
            if not location:
                raise UntrustedSourceError(
                    f"Redirect response missing Location header for {current_url}"
                )
            current_url = _resolve_allowlisted_redirect(current_url, location, allowlist)
            continue
        if not is_allowlisted_url(str(resp.url), allowlist):
            raise UntrustedSourceError(
                f"Final response URL is not on trusted domain allowlist: {resp.url}"
            )
        resp.raise_for_status()
        return resp
    raise UntrustedSourceError(f"Exceeded max_redirects ({max_redirects}) for {url}")


def _download_bounded_bytes(
    url: str,
    *,
    max_bytes: int,
    allowlist: tuple[str, ...],
    timeout_s: float,
    user_agent: str,
    client: Optional[httpx.Client],
    max_redirects: int = 5,
) -> bytes:
    if not is_allowlisted_url(url, allowlist):
        raise UntrustedSourceError(f"URL is not on trusted domain allowlist: {url}")

    headers = {"User-Agent": user_agent}
    owns_client = client is None
    http_client = client or httpx.Client(headers=headers, timeout=timeout_s, follow_redirects=False)
    try:
        current_url = url
        for _ in range(max_redirects + 1):
            if not is_allowlisted_url(current_url, allowlist):
                raise UntrustedSourceError(
                    f"URL is not on trusted domain allowlist: {current_url}"
                )
            with http_client.stream(
                "GET",
                current_url,
                headers=headers,
                timeout=timeout_s,
                follow_redirects=False,
            ) as resp:
                if resp.is_redirect:
                    location = resp.headers.get("location")
                    if not location:
                        raise UntrustedSourceError(
                            f"Redirect response missing Location header for {current_url}"
                        )
                    current_url = _resolve_allowlisted_redirect(
                        current_url, location, allowlist
                    )
                    continue
                if not is_allowlisted_url(str(resp.url), allowlist):
                    raise UntrustedSourceError(
                        f"Final response URL is not on trusted domain allowlist: {resp.url}"
                    )
                resp.raise_for_status()
                content_length = resp.headers.get("content-length")
                if content_length and content_length.isdigit() and int(content_length) > max_bytes:
                    raise PayloadBoundsError(
                        f"PDF Content-Length ({content_length}) exceeds max_bytes={max_bytes}"
                    )
                chunks: list[bytes] = []
                total = 0
                for chunk in resp.iter_bytes():
                    total += len(chunk)
                    if total > max_bytes:
                        raise PayloadBoundsError(
                            f"Downloaded PDF exceeds max_bytes={max_bytes} limit"
                        )
                    chunks.append(chunk)
                return b"".join(chunks)
        raise UntrustedSourceError(f"Exceeded max_redirects ({max_redirects}) for {url}")
    finally:
        if owns_client:
            http_client.close()


def extract_pdf_text_safe(
    pdf_bytes_or_url: Union[bytes, str],
    *,
    max_bytes: int = 2_000_000,
    max_pages: int = 10,
    allowlist: tuple[str, ...] = TRUSTED_PRIMARY_DOMAINS,
    timeout_s: float = 15.0,
    user_agent: str = "PromptWaves-SignalDesk/0.1 (research-educational)",
    client: Optional[httpx.Client] = None,
) -> str:
    """Extract sanitized plain text from a PDF with strict domain allowlist and size/page bounds."""
    if max_bytes <= 0:
        raise ValueError("max_bytes must be positive")
    if max_pages <= 0:
        raise ValueError("max_pages must be positive")

    if isinstance(pdf_bytes_or_url, str):
        raw_bytes = _download_bounded_bytes(
            pdf_bytes_or_url,
            max_bytes=max_bytes,
            allowlist=allowlist,
            timeout_s=timeout_s,
            user_agent=user_agent,
            client=client,
        )
    elif isinstance(pdf_bytes_or_url, (bytes, bytearray)):
        raw_bytes = bytes(pdf_bytes_or_url)
        if len(raw_bytes) > max_bytes:
            raise PayloadBoundsError(
                f"PDF bytes ({len(raw_bytes)}) exceed max_bytes={max_bytes} limit"
            )
    else:
        raise TypeError("pdf_bytes_or_url must be bytes or an HTTPS URL string")

    if not raw_bytes.lstrip().startswith(b"%PDF"):
        raise ValueError("Payload is not a valid PDF header (%PDF)")

    reader = PdfReader(io.BytesIO(raw_bytes))
    extracted_pages: list[str] = []
    for page in reader.pages[:max_pages]:
        page_text = page.extract_text() or ""
        cleaned = sanitize_extracted_text(page_text)
        if cleaned:
            extracted_pages.append(cleaned)

    return "\n".join(extracted_pages)


def load_fixture_filings(
    settings: Optional[DeskSettings] = None,
) -> tuple[list[EvidenceRecord], list[FactItem]]:
    """Load curated corporate filing EvidenceRecords and linked FactItems from fixtures."""
    cfg = settings or get_settings()
    fixture_dir = cfg.resolve_path(cfg.fixture_dir)
    evidences_path = fixture_dir / "evidences.json"
    facts_path = fixture_dir / "facts.json"

    raw_evidences = json.loads(evidences_path.read_text(encoding="utf-8"))
    filings = [
        EvidenceRecord.model_validate(item)
        for item in raw_evidences
        if item.get("source_type") == SourceType.FILING.value
    ]
    filing_ids = {ev.evidence_id for ev in filings}

    raw_facts = json.loads(facts_path.read_text(encoding="utf-8"))
    facts = [
        FactItem.model_validate(item)
        for item in raw_facts
        if item.get("evidence_id") in filing_ids
    ]
    return filings, facts


def _parse_nse_datetime(raw_dt: Optional[str]) -> Optional[datetime]:
    if not raw_dt:
        return None
    cleaned = raw_dt.strip()
    for fmt in ("%d-%b-%Y %H:%M:%S", "%d-%b-%Y"):
        try:
            return datetime.strptime(cleaned, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def fetch_live_nse_announcements(
    symbol: str,
    *,
    settings: Optional[DeskSettings] = None,
    max_items: int = 5,
    timeout_s: Optional[float] = None,
    client: Optional[httpx.Client] = None,
    allowlist: tuple[str, ...] = TRUSTED_PRIMARY_DOMAINS,
    extract_pdf: bool = False,
    max_bytes: int = 2_000_000,
    max_pages: int = 5,
) -> list[EvidenceRecord]:
    """Fetch live corporate announcements for an NSE symbol using session cookies."""
    cfg = settings or get_settings()
    effective_timeout = timeout_s if timeout_s is not None else cfg.http_timeout_s
    clean_symbol = symbol.strip().upper().replace(".NS", "")
    headers = {"User-Agent": f"Mozilla/5.0 ({cfg.user_agent})"}

    owns_client = client is None
    http_client = client or httpx.Client(headers=headers, timeout=effective_timeout, follow_redirects=False)
    records: list[EvidenceRecord] = []

    try:
        safe_allowlisted_get(
            NSE_HOME_URL,
            allowlist=allowlist,
            headers=headers,
            timeout_s=effective_timeout,
            client=http_client,
        )
        resp = safe_allowlisted_get(
            NSE_ANNOUNCEMENTS_URL,
            allowlist=allowlist,
            params={"index": "equities", "symbol": clean_symbol},
            headers={**headers, "Referer": NSE_HOME_URL},
            timeout_s=effective_timeout,
            client=http_client,
        )
        items: list[dict[str, Any]] = resp.json()
        now = datetime.now(timezone.utc)

        for idx, item in enumerate(items[:max_items]):
            attachment_url = (item.get("attchmntFile") or "").strip()
            subject = (item.get("desc") or "Exchange Announcement").strip()
            summary = sanitize_extracted_text(item.get("attchmntText") or subject)
            published_at = _parse_nse_datetime(item.get("an_dt"))
            seq_id = str(item.get("seq_id") or idx)

            url = attachment_url or f"{NSE_ANNOUNCEMENTS_URL}?index=equities&symbol={clean_symbol}"
            trusted = is_allowlisted_url(url, allowlist)
            verification = (
                VerificationStatus.VERIFIED if trusted else VerificationStatus.PENDING_VERIFICATION
            )
            reasons = (
                ["OFFICIAL_DOMAIN_NSE_ARCHIVES", "LIVE_EXCHANGE_ANNOUNCEMENT"]
                if trusted
                else ["UNVERIFIED_ATTACHMENT_DOMAIN"]
            )

            excerpt = summary
            if extract_pdf and trusted and url.lower().endswith(".pdf"):
                try:
                    pdf_text = extract_pdf_text_safe(
                        url,
                        max_bytes=max_bytes,
                        max_pages=max_pages,
                        allowlist=allowlist,
                        timeout_s=effective_timeout,
                        user_agent=headers["User-Agent"],
                        client=http_client,
                    )
                    if pdf_text:
                        excerpt = f"{summary} | PDF Excerpt: {pdf_text[:600]}"
                except (UntrustedSourceError, PayloadBoundsError, httpx.HTTPError, ValueError):
                    reasons.append("PDF_EXTRACTION_SKIPPED")

            records.append(
                EvidenceRecord(
                    evidence_id=f"ev-live-nse-{clean_symbol.lower()}-{seq_id}",
                    publisher=f"NSE India / {item.get('sm_name') or clean_symbol}",
                    source_type=SourceType.FILING,
                    symbol=clean_symbol,
                    scope=item.get("smIndustry") or None,
                    canonical_url=url,
                    published_at=published_at,
                    retrieved_at=now,
                    locator=EvidenceLocator(
                        page=1 if extract_pdf else None,
                        section=subject,
                        note=f"NSE announcement seq_id={seq_id}",
                    ),
                    title=subject,
                    excerpt=excerpt,
                    verification_status=verification,
                    freshness_status=FreshnessStatus.FRESH,
                    reason_codes=reasons,
                    is_synthetic=False,
                )
            )
    finally:
        if owns_client:
            http_client.close()

    return records
