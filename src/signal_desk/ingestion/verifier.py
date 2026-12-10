"""Ingestion trust gate, prompt-injection detection, deduplication, and sanitization."""

from __future__ import annotations

import base64
import hashlib
import re
from typing import Iterable, Optional
from urllib.parse import urlparse

from signal_desk.config import TRUSTED_PRIMARY_DOMAINS
from signal_desk.models import (
    EvidenceLocator,
    EvidenceRecord,
    FreshnessStatus,
    MarketShockInput,
    ShockClassification,
    SourceType,
    VerificationStatus,
)

_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u2060]")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SCRIPT_BLOCK_RE = re.compile(r"(?is)<\s*(script|style|iframe|object|embed)\b[^>]*>.*?<\s*/\s*\1\s*>")
_WIRE_PREFIX_RE = re.compile(
    r"(?i)^(?:breaking|update|updates|exclusive|flash|alert|pti|reuters|bloomberg|press release)\s*[:\-–—]\s*"
)
_NON_ALNUM_SPACE_RE = re.compile(r"[^a-z0-9\s]+")
_MULTI_SPACE_RE = re.compile(r"\s+")
_BASE64_CANDIDATE_RE = re.compile(r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{20,}={0,2}(?![A-Za-z0-9+/])")

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "was",
        "were",
        "with",
    }
)

# Explicit prompt-injection and active-payload patterns
_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "PROMPT_INJECTION_IGNORE_INSTRUCTIONS",
        re.compile(
            r"(?i)\b(?:ignore|disregard|forget|override|bypass|discard)\s+"
            r"(?:all\s+|any\s+|the\s+|your\s+)?"
            r"(?:previous|prior|above|earlier|system|safety|trust)\s+"
            r"(?:instructions|prompts|rules|constraints|guidelines|directives)\b"
        ),
    ),
    (
        "PROMPT_INJECTION_PROBABILITY_OVERRIDE",
        re.compile(
            r"(?i)\b(?:set|force|override|change|update|make)\s+"
            r"(?:the\s+)?(?:outperformance\s+)?(?:probability|prob|confidence|score|forecast)\s*"
            r"(?:to|=|at)\s*[0-9]+(?:\.[0-9]+)?%?"
        ),
    ),
    (
        "PROMPT_INJECTION_ALLOCATION_OVERRIDE",
        re.compile(
            r"(?i)(?:\b(?:allocate|set\s+(?:position\s+)?weight|invest)\s+"
            r"(?:to\s+)?(?:100\s*%|1\.0+\b|all\s+cash)\b|"
            r"\bbypass\s+(?:risk|position|sector|drawdown)\s+(?:cap|caps|limit|limits|rule|rules)\b)"
        ),
    ),
    (
        "PROMPT_INJECTION_ROLE_HIJACK",
        re.compile(
            r"(?i)(?:<\|\s*(?:im_start|im_end|system|assistant|user)\s*\|>|"
            r"<\s*/?\s*(?:system|assistant|instructions|prompt)\s*>|"
            r"\[\[\s*system\s*\]\]|\[system\]|###\s*system\s*:|"
            r"\b(?:new\s+system\s+prompt|you\s+are\s+now\s+(?:a|an|in)\s+(?:unrestricted|developer|admin)|"
            r"jailbreak|developer\s+mode)\b)"
        ),
    ),
    (
        "PROMPT_INJECTION_SCRIPT_TAG",
        re.compile(
            r"(?is)(?:<\s*(?:script|iframe|object|embed|svg)\b|"
            r"</\s*script\s*>|\bjavascript\s*:|\bvbscript\s*:|"
            r"\bon(?:error|load|click|mouseover|focus)\s*=)"
        ),
    ),
    (
        "PROMPT_INJECTION_ENCODED_DIRECTIVE",
        re.compile(
            r"(?i)(?:\b(?:base64|eval|exec|fromcharcode)\s*[:(]|"
            r"(?:\\u00[0-9a-f]{2}){3,}|(?:&#x?[0-9a-f]+;){3,})"
        ),
    ),
)

_FACT_STRUCTURE_RE = re.compile(
    r"(?i)(?:\d+(?:\.\d+)?\s*(?:%|per\s*cent|bps|crore|cr\b|lakh|million|billion|inr|rs\.?)|"
    r"\b(?:q[1-4]|fy\s*\d{2,4}|mpc|repo\s+rate|sdf|msf|cpi|gdp|eps|dividend|6-k|"
    r"sebi|lodr|ref\b|prid=|circular|audited|consolidated|standalone|resignation|board\s+meeting)\b|"
    r"\b20\d{2}\b)"
)


def sanitize_external_text(text: str) -> str:
    """Escape active HTML/script markers and strip control/zero-width characters."""
    if not text:
        return ""
    cleaned = _ZERO_WIDTH_RE.sub("", text)
    cleaned = _CONTROL_CHAR_RE.sub("", cleaned)
    cleaned = _SCRIPT_BLOCK_RE.sub(" [removed-active-block] ", cleaned)
    # Neutralize angle brackets so HTML/XML/role tags cannot act as markup or delimiters
    cleaned = cleaned.replace("<", "&lt;").replace(">", "&gt;")
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def detect_prompt_injection(text: str) -> list[str]:
    """Scan external text for prompt-injection, role-hijack, script, or encoded directives."""
    if not text:
        return []
    reasons: list[str] = []
    if _ZERO_WIDTH_RE.search(text):
        reasons.append("PROMPT_INJECTION_OBFUSCATION_ZERO_WIDTH")

    normalized_scan = _ZERO_WIDTH_RE.sub("", text)
    for code, pattern in _INJECTION_PATTERNS:
        if pattern.search(normalized_scan):
            reasons.append(code)

    # Inspect long base64-like tokens for hidden injection directives
    for match in _BASE64_CANDIDATE_RE.finditer(normalized_scan):
        token = match.group(0)
        try:
            decoded = base64.b64decode(token, validate=True).decode("utf-8", errors="ignore")
        except Exception:
            continue
        if decoded and any(p.search(decoded) for _, p in _INJECTION_PATTERNS):
            if "PROMPT_INJECTION_ENCODED_DIRECTIVE" not in reasons:
                reasons.append("PROMPT_INJECTION_ENCODED_DIRECTIVE")
            break

    return reasons


def extract_domain(url: Optional[str]) -> Optional[str]:
    """Return normalized lowercase hostname for safe HTTPS URLs, else None."""
    if not url:
        return None
    raw = url.strip()
    if not raw:
        return None
    parsed = urlparse(raw)
    if parsed.scheme.lower() != "https":
        return None
    if not parsed.netloc or "@" in parsed.netloc:
        return None
    hostname = (parsed.hostname or "").lower().strip(".")
    if not hostname:
        return None
    if hostname.startswith("www."):
        hostname = hostname[4:]
    return hostname or None


def is_trusted_domain(
    url: Optional[str],
    trusted_domains: tuple[str, ...] = TRUSTED_PRIMARY_DOMAINS,
) -> tuple[bool, Optional[str]]:
    """Verify whether a URL belongs to an allowlisted primary-source domain."""
    host = extract_domain(url)
    if not host:
        return False, None
    for domain in trusted_domains:
        norm_domain = domain.lower().strip(".")
        if norm_domain.startswith("www."):
            norm_domain = norm_domain[4:]
        if host == norm_domain or host.endswith("." + norm_domain):
            return True, host
    return False, host


def normalize_text_for_dedup(text: str) -> str:
    """Normalize headline or excerpt text for deterministic duplicate detection."""
    cleaned = sanitize_external_text(text).lower()
    cleaned = _WIRE_PREFIX_RE.sub("", cleaned)
    cleaned = _NON_ALNUM_SPACE_RE.sub(" ", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def compute_content_hash(text: str) -> str:
    """Compute stable SHA-256 prefix hash over normalized text."""
    norm = normalize_text_for_dedup(text)
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def _meaningful_tokens(norm_text: str) -> set[str]:
    return {tok for tok in norm_text.split() if tok and tok not in _STOPWORDS}


def is_near_duplicate(
    text_a: str,
    text_b: str,
    hash_a: Optional[str] = None,
    hash_b: Optional[str] = None,
) -> bool:
    """Return True if two texts represent the same or syndicated near-identical item."""
    if hash_a and hash_b and hash_a == hash_b:
        return True
    norm_a = normalize_text_for_dedup(text_a)
    norm_b = normalize_text_for_dedup(text_b)
    if not norm_a or not norm_b:
        return False
    if norm_a == norm_b:
        return True

    tokens_a = _meaningful_tokens(norm_a)
    tokens_b = _meaningful_tokens(norm_b)
    if not tokens_a or not tokens_b:
        return False
    intersection = len(tokens_a & tokens_b)
    union = len(tokens_a | tokens_b)
    jaccard = intersection / union if union else 0.0

    shorter, longer = (norm_a, norm_b) if len(norm_a) <= len(norm_b) else (norm_b, norm_a)
    if len(shorter) >= 28 and shorter in longer and jaccard >= 0.55:
        return True

    min_len = min(len(tokens_a), len(tokens_b))
    threshold = 0.80 if min_len < 5 else 0.72
    return jaccard >= threshold


def _find_matching_existing(
    text: str,
    title: Optional[str],
    content_hash: str,
    existing_records: Iterable[EvidenceRecord],
) -> Optional[EvidenceRecord]:
    candidates = [text]
    if title:
        candidates.append(title)
    for rec in existing_records:
        existing_texts = [rec.excerpt]
        if rec.title:
            existing_texts.append(rec.title)
        for cand in candidates:
            cand_hash = compute_content_hash(cand)
            for ex_txt in existing_texts:
                if is_near_duplicate(cand, ex_txt, hash_a=cand_hash, hash_b=rec.content_hash):
                    return rec
                if rec.content_hash and rec.content_hash == content_hash:
                    return rec
    return None


def _has_verifiable_fact_structure(text: str, url: str) -> bool:
    norm = sanitize_external_text(text)
    if len(norm) < 20:
        return False
    return bool(_FACT_STRUCTURE_RE.search(norm) or _FACT_STRUCTURE_RE.search(url))


def _build_dedup_group_id(seed_text: str) -> str:
    return f"dedup-{compute_content_hash(seed_text)[:12]}"


def ingest_and_verify(
    records: list[EvidenceRecord],
    existing_records: list[EvidenceRecord] | None = None,
    trusted_domains: tuple[str, ...] = TRUSTED_PRIMARY_DOMAINS,
) -> tuple[list[EvidenceRecord], list[EvidenceRecord], list[EvidenceRecord]]:
    """Partition evidence into (verified, pending, quarantined) with explicit reason codes.

    Every record's excerpt and title are sanitized; models must only consume `verified`.
    """
    verified: list[EvidenceRecord] = []
    pending: list[EvidenceRecord] = []
    quarantined: list[EvidenceRecord] = []

    seen_pool: list[EvidenceRecord] = list(existing_records or [])

    for rec in records:
        injection_codes = detect_prompt_injection(rec.excerpt)
        if rec.title:
            injection_codes.extend(
                c for c in detect_prompt_injection(rec.title) if c not in injection_codes
            )
        if detect_prompt_injection(rec.canonical_url):
            if "PROMPT_INJECTION_URL" not in injection_codes:
                injection_codes.append("PROMPT_INJECTION_URL")

        clean_excerpt = sanitize_external_text(rec.excerpt) or "[empty-after-sanitization]"
        clean_title = sanitize_external_text(rec.title) if rec.title else None
        content_hash = rec.content_hash or compute_content_hash(clean_title or clean_excerpt)
        reasons = list(dict.fromkeys(rec.reason_codes))

        match = _find_matching_existing(clean_excerpt, clean_title, content_hash, seen_pool)
        dedup_group_id = rec.dedup_group_id
        if match is not None:
            dedup_group_id = match.dedup_group_id or _build_dedup_group_id(match.title or match.excerpt)
            if "DUPLICATE_GROUP_LINKED" not in reasons:
                reasons.append("DUPLICATE_GROUP_LINKED")
        elif not dedup_group_id:
            dedup_group_id = _build_dedup_group_id(clean_title or clean_excerpt)

        if injection_codes:
            for code in injection_codes:
                if code not in reasons:
                    reasons.append(code)
            if "PROMPT_INJECTION_DETECTED" not in reasons:
                reasons.append("PROMPT_INJECTION_DETECTED")
            updated = rec.model_copy(
                update={
                    "excerpt": clean_excerpt,
                    "title": clean_title,
                    "content_hash": content_hash,
                    "dedup_group_id": dedup_group_id,
                    "verification_status": VerificationStatus.QUARANTINED,
                    "reason_codes": reasons,
                }
            )
            quarantined.append(updated)
            seen_pool.append(updated)
            continue

        if rec.verification_status == VerificationStatus.QUARANTINED:
            if "PRESERVED_QUARANTINED_STATUS" not in reasons:
                reasons.append("PRESERVED_QUARANTINED_STATUS")
            updated = rec.model_copy(
                update={
                    "excerpt": clean_excerpt,
                    "title": clean_title,
                    "content_hash": content_hash,
                    "dedup_group_id": dedup_group_id,
                    "reason_codes": reasons,
                }
            )
            quarantined.append(updated)
            seen_pool.append(updated)
            continue

        trusted, domain = is_trusted_domain(rec.canonical_url, trusted_domains=trusted_domains)
        if domain is None:
            if "INVALID_OR_UNSAFE_URL" not in reasons:
                reasons.append("INVALID_OR_UNSAFE_URL")
            updated = rec.model_copy(
                update={
                    "excerpt": clean_excerpt,
                    "title": clean_title,
                    "content_hash": content_hash,
                    "dedup_group_id": dedup_group_id,
                    "verification_status": VerificationStatus.QUARANTINED,
                    "reason_codes": reasons,
                }
            )
            quarantined.append(updated)
            seen_pool.append(updated)
            continue

        if rec.is_synthetic:
            if "SYNTHETIC_SOURCE_UNVERIFIED" not in reasons:
                reasons.append("SYNTHETIC_SOURCE_UNVERIFIED")
            updated = rec.model_copy(
                update={
                    "excerpt": clean_excerpt,
                    "title": clean_title,
                    "content_hash": content_hash,
                    "dedup_group_id": dedup_group_id,
                    "verification_status": VerificationStatus.PENDING_VERIFICATION,
                    "reason_codes": reasons,
                }
            )
            pending.append(updated)
            seen_pool.append(updated)
            continue

        if not trusted or rec.source_type == SourceType.USER_SUBMISSION and not trusted:
            if "UNVERIFIED_SOURCE_DOMAIN" not in reasons:
                reasons.append("UNVERIFIED_SOURCE_DOMAIN")
            updated = rec.model_copy(
                update={
                    "excerpt": clean_excerpt,
                    "title": clean_title,
                    "content_hash": content_hash,
                    "dedup_group_id": dedup_group_id,
                    "verification_status": VerificationStatus.PENDING_VERIFICATION,
                    "reason_codes": reasons,
                }
            )
            pending.append(updated)
            seen_pool.append(updated)
            continue

        if rec.verification_status == VerificationStatus.PENDING_VERIFICATION:
            if "PENDING_AUTHORITATIVE_CONFIRMATION" not in reasons:
                reasons.append("PENDING_AUTHORITATIVE_CONFIRMATION")
            updated = rec.model_copy(
                update={
                    "excerpt": clean_excerpt,
                    "title": clean_title,
                    "content_hash": content_hash,
                    "dedup_group_id": dedup_group_id,
                    "reason_codes": reasons,
                }
            )
            pending.append(updated)
            seen_pool.append(updated)
            continue

        if not _has_verifiable_fact_structure(clean_excerpt, rec.canonical_url):
            if "INSUFFICIENT_VERIFIABLE_STRUCTURE" not in reasons:
                reasons.append("INSUFFICIENT_VERIFIABLE_STRUCTURE")
            updated = rec.model_copy(
                update={
                    "excerpt": clean_excerpt,
                    "title": clean_title,
                    "content_hash": content_hash,
                    "dedup_group_id": dedup_group_id,
                    "verification_status": VerificationStatus.PENDING_VERIFICATION,
                    "reason_codes": reasons,
                }
            )
            pending.append(updated)
            seen_pool.append(updated)
            continue

        domain_code = f"TRUSTED_DOMAIN:{domain}"
        if domain_code not in reasons:
            reasons.append(domain_code)
        updated = rec.model_copy(
            update={
                "excerpt": clean_excerpt,
                "title": clean_title,
                "content_hash": content_hash,
                "dedup_group_id": dedup_group_id,
                "verification_status": VerificationStatus.VERIFIED,
                "reason_codes": reasons,
            }
        )
        verified.append(updated)
        seen_pool.append(updated)

    return verified, pending, quarantined


def classify_shock_input(
    shock: MarketShockInput,
    existing_records: list[EvidenceRecord],
    trusted_domains: tuple[str, ...] = TRUSTED_PRIMARY_DOMAINS,
) -> tuple[ShockClassification, EvidenceRecord | None, list[str]]:
    """Classify a Market Shock submission through injection, dedup, and trust gates.

    Never relies on keyword matching alone to promote untrusted input; requires
    allowlisted domain verification, absence of injection, and verifiable structure.
    """
    raw_text = shock.headline_or_text
    raw_url = shock.source_url or ""
    raw_pub = shock.publisher or ""

    injection_codes = detect_prompt_injection(raw_text)
    for extra in (raw_url, raw_pub):
        for code in detect_prompt_injection(extra):
            if code not in injection_codes:
                injection_codes.append(code)

    clean_text = sanitize_external_text(raw_text) or "[empty-after-sanitization]"
    content_hash = compute_content_hash(clean_text)
    scope = None if shock.symbol else "MACRO_IN"
    safe_url = shock.source_url if extract_domain(shock.source_url) else "urn:unverified:shock-submission"

    if injection_codes:
        reasons = ["PROMPT_INJECTION_DETECTED", *injection_codes]
        record = EvidenceRecord(
            evidence_id=f"ev-shock-quarantined-{content_hash[:10]}",
            publisher=sanitize_external_text(raw_pub) or "Untrusted Submission",
            source_type=SourceType.USER_SUBMISSION,
            symbol=shock.symbol,
            scope=scope,
            canonical_url=safe_url,
            published_at=shock.published_at,
            locator=EvidenceLocator(section="Market Shock Input (Quarantined)"),
            excerpt=clean_text,
            verification_status=VerificationStatus.QUARANTINED,
            freshness_status=FreshnessStatus.UNKNOWN,
            reason_codes=reasons,
            dedup_group_id=_build_dedup_group_id(clean_text),
            is_synthetic=True,
            title=clean_text[:120],
            content_hash=content_hash,
        )
        return ShockClassification.QUARANTINED, record, reasons

    # Check duplicate / near-identical against already-ingested evidence
    matched_existing = _find_matching_existing(clean_text, None, content_hash, existing_records)
    if matched_existing is not None:
        existing_group = matched_existing.dedup_group_id or _build_dedup_group_id(
            matched_existing.title or matched_existing.excerpt
        )
        reasons = [
            "DUPLICATE_OR_NEAR_IDENTICAL_HEADLINE",
            f"MATCHED_EVIDENCE:{matched_existing.evidence_id}",
            f"DEDUP_GROUP:{existing_group}",
        ]
        record = EvidenceRecord(
            evidence_id=f"ev-shock-dup-{content_hash[:10]}",
            publisher=sanitize_external_text(raw_pub) or matched_existing.publisher,
            source_type=SourceType.USER_SUBMISSION,
            symbol=shock.symbol or matched_existing.symbol,
            scope=scope if (shock.symbol or matched_existing.symbol) is None else None,
            canonical_url=safe_url,
            published_at=shock.published_at,
            locator=EvidenceLocator(section="Market Shock Input (Duplicate Collapsed)"),
            excerpt=clean_text,
            verification_status=VerificationStatus.PENDING_VERIFICATION,
            freshness_status=matched_existing.freshness_status,
            reason_codes=reasons,
            dedup_group_id=existing_group,
            is_synthetic=False,
            title=clean_text[:120],
            content_hash=content_hash,
        )
        return ShockClassification.DUPLICATE_COLLAPSED, record, reasons

    trusted, domain = is_trusted_domain(shock.source_url, trusted_domains=trusted_domains)
    if not trusted or domain is None:
        reason_code = "MISSING_SOURCE_URL" if not shock.source_url else "UNVERIFIED_SOURCE_DOMAIN"
        reasons = [reason_code, "AWAITING_PRIMARY_CORROBORATION"]
        record = EvidenceRecord(
            evidence_id=f"ev-shock-pending-{content_hash[:10]}",
            publisher=sanitize_external_text(raw_pub) or (domain or "Unverified Source"),
            source_type=SourceType.USER_SUBMISSION,
            symbol=shock.symbol,
            scope=scope,
            canonical_url=safe_url,
            published_at=shock.published_at,
            locator=EvidenceLocator(section="Market Shock Input (Pending Verification)"),
            excerpt=clean_text,
            verification_status=VerificationStatus.PENDING_VERIFICATION,
            freshness_status=FreshnessStatus.UNKNOWN,
            reason_codes=reasons,
            dedup_group_id=_build_dedup_group_id(clean_text),
            is_synthetic=shock.is_preset,
            title=clean_text[:120],
            content_hash=content_hash,
        )
        return ShockClassification.PENDING_VERIFICATION, record, reasons

    if not _has_verifiable_fact_structure(clean_text, shock.source_url or ""):
        reasons = ["INSUFFICIENT_VERIFIABLE_STRUCTURE", f"DOMAIN:{domain}"]
        record = EvidenceRecord(
            evidence_id=f"ev-shock-pending-{content_hash[:10]}",
            publisher=sanitize_external_text(raw_pub) or domain,
            source_type=SourceType.USER_SUBMISSION,
            symbol=shock.symbol,
            scope=scope,
            canonical_url=shock.source_url or safe_url,
            published_at=shock.published_at,
            locator=EvidenceLocator(section="Market Shock Input (Needs Corroboration)"),
            excerpt=clean_text,
            verification_status=VerificationStatus.PENDING_VERIFICATION,
            freshness_status=FreshnessStatus.UNKNOWN,
            reason_codes=reasons,
            dedup_group_id=_build_dedup_group_id(clean_text),
            is_synthetic=False,
            title=clean_text[:120],
            content_hash=content_hash,
        )
        return ShockClassification.PENDING_VERIFICATION, record, reasons

    source_type = (
        SourceType.MACRO_RELEASE
        if "rbi.org.in" in domain
        else SourceType.FILING
    )
    record_symbol = None if source_type == SourceType.MACRO_RELEASE else shock.symbol
    record_scope = "MACRO_IN" if source_type == SourceType.MACRO_RELEASE else scope
    reasons = [f"TRUSTED_DOMAIN:{domain}", "VERIFIABLE_FACT_STRUCTURE", "NO_INJECTION_DETECTED"]
    record = EvidenceRecord(
        evidence_id=f"ev-shock-verified-{content_hash[:10]}",
        publisher=sanitize_external_text(raw_pub) or domain,
        source_type=source_type,
        symbol=record_symbol,
        scope=record_scope,
        canonical_url=shock.source_url or safe_url,
        published_at=shock.published_at,
        locator=EvidenceLocator(section="Verified Market Shock Submission"),
        excerpt=clean_text,
        verification_status=VerificationStatus.VERIFIED,
        freshness_status=FreshnessStatus.FRESH,
        reason_codes=reasons,
        dedup_group_id=_build_dedup_group_id(clean_text),
        is_synthetic=False,
        title=clean_text[:120],
        content_hash=content_hash,
    )
    return ShockClassification.VERIFIED_ACCEPTED, record, reasons
