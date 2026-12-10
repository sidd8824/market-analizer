"""Strict citation verification, numeric grounding, and advisory entailment checks."""

from __future__ import annotations

import math
import re
from typing import Iterable, Optional, Union

from pydantic import Field

from signal_desk.models import (
    CitationRef,
    DeskModel,
    EvidenceRecord,
    FactItem,
    JudgeSynthesis,
    VerificationStatus,
    WatchlistConfig,
)

# Matches numbers including Indian/international comma grouping, allowing sentence-ending periods
_NUMBER_TOKEN_RE = re.compile(r"(?<!\d\.)(?<![A-Za-z0-9.])[-+]?\d[\d,]*(?:\.\d+)?(?![A-Za-z0-9]|\.\d)")
_CURRENCY_ATTACHED_RE = re.compile(r"(?i)(?:₹|\b(?:rs\.?|inr))(?=\d)")
_WORD_RE = re.compile(r"[a-z0-9]{2,}")
_CORP_SUFFIX_RE = re.compile(r"\b(?:limited|ltd|inc|corp|corporation|pvt|private|plc)\b\.?", re.IGNORECASE)

_STOPWORDS = frozenset(
    {
        "a",
        "about",
        "above",
        "after",
        "all",
        "also",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "because",
        "been",
        "below",
        "between",
        "both",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "during",
        "each",
        "for",
        "from",
        "had",
        "has",
        "have",
        "having",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "more",
        "most",
        "near",
        "no",
        "not",
        "of",
        "on",
        "or",
        "other",
        "our",
        "out",
        "over",
        "per",
        "quarter",
        "remain",
        "remains",
        "reported",
        "said",
        "same",
        "should",
        "since",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "under",
        "up",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "will",
        "with",
        "would",
    }
)

_DEFAULT_ENTITY_ALIASES: dict[str, tuple[str, ...]] = {
    "TCS": ("tcs", "tata consultancy services"),
    "INFY": ("infy", "infosys"),
    "HDFCBANK": ("hdfcbank", "hdfc bank"),
}


def build_entity_aliases(watchlist: Optional[WatchlistConfig] = None) -> dict[str, tuple[str, ...]]:
    """Build normalized entity alias map from WatchlistConfig or fallback defaults."""
    if watchlist is None:
        return dict(_DEFAULT_ENTITY_ALIASES)
    aliases: dict[str, tuple[str, ...]] = {}
    for asset in watchlist.equities:
        sym_upper = asset.symbol.upper()
        candidates = [asset.symbol.lower()]
        stripped_name = " ".join(_CORP_SUFFIX_RE.sub("", asset.name).split()).strip().lower()
        if stripped_name and stripped_name not in candidates:
            candidates.append(stripped_name)
        full_name = asset.name.strip().lower()
        if full_name and full_name not in candidates:
            candidates.append(full_name)
        if sym_upper in _DEFAULT_ENTITY_ALIASES:
            for extra in _DEFAULT_ENTITY_ALIASES[sym_upper]:
                if extra not in candidates:
                    candidates.append(extra)
        aliases[sym_upper] = tuple(candidates)
    return aliases


def _build_date_or_code_strip_re(
    horizon_sessions: int = 20,
    benchmark_name: str = "NIFTY 50",
) -> re.Pattern[str]:
    h = max(1, int(horizon_sessions))
    bench_tokens = [re.escape(part) for part in benchmark_name.strip().split() if part]
    bench_pat = r"\b" + r"\s*".join(bench_tokens) + r"\b" if bench_tokens else r"\bnifty\s*50\b"
    return re.compile(
        rf"(?i)(?:\b(?:20\d{{2}}[-/]\d{{1,2}}[-/]\d{{1,2}}|20\d{{2}}[-/]\d{{2,4}})\b|"
        rf"\bq[1-4]\b|\bfy\s*\d{{2,4}}\b|{bench_pat}|\bnifty\s*50\b|\b(?:p|page)\.?\s*\d+\b|"
        rf"\b(?:1st|2nd|3rd|\d+th)\b|\b20\d{{2}}\b|\bnext\s+{h}\s+(?:trading\s+)?sessions?\b|"
        rf"\b{h}[-\s]+(?:trading[-\s]+)?sessions?\b|\bT\+{h}\b)"
    )

_OPPOSITE_DIRECTIONS: tuple[tuple[frozenset[str], frozenset[str]], ...] = (
    (
        frozenset({"hike", "hiked", "hikes", "increase", "increased", "raise", "raised", "grew", "growth", "higher", "rose", "up"}),
        frozenset({"cut", "cuts", "decrease", "decreased", "reduce", "reduced", "lower", "fell", "declined", "decline", "drop", "dropped", "shrunk"}),
    ),
    (
        frozenset({"unchanged", "hold", "held", "paused", "pause", "maintained"}),
        frozenset({"hiked", "hike", "cut", "cuts", "raised", "lowered"}),
    ),
    (
        frozenset({"profit", "surplus", "beat"}),
        frozenset({"loss", "deficit", "miss"}),
    ),
)


class CitationValidationResult(DeskModel):
    """Structured outcome of validating citation IDs, numbers, and entailment."""

    is_valid: bool
    valid_citations: list[CitationRef] = Field(default_factory=list)
    rejected_citations: list[CitationRef] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    entailment_warnings: list[str] = Field(default_factory=list)


def _normalize_verified_map(
    verified_evidence: dict[str, EvidenceRecord] | Iterable[EvidenceRecord],
) -> dict[str, EvidenceRecord]:
    if isinstance(verified_evidence, dict):
        return {
            ev_id: rec
            for ev_id, rec in verified_evidence.items()
            if rec.verification_status == VerificationStatus.VERIFIED
        }
    return {
        rec.evidence_id: rec
        for rec in verified_evidence
        if rec.verification_status == VerificationStatus.VERIFIED
    }


def extract_numbers_from_text(text: str) -> list[float]:
    """Extract all finite numeric values from text, preserving sign and normalizing commas."""
    if not text:
        return []
    normalized = _CURRENCY_ATTACHED_RE.sub(" ", text)
    values: list[float] = []
    for match in _NUMBER_TOKEN_RE.finditer(normalized):
        raw = match.group(0).replace(",", "")
        try:
            num = float(raw)
        except ValueError:
            continue
        if math.isfinite(num):
            values.append(num)
    return values


def _parse_single_cited_number(val: Union[float, int, str]) -> Optional[float]:
    """Parse a single numeric citation value; fail closed (None) on ambiguity."""
    if isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        num = float(val)
        return num if math.isfinite(num) else None
    text = _CURRENCY_ATTACHED_RE.sub(" ", str(val).strip())
    if not text:
        return None
    matches = _NUMBER_TOKEN_RE.findall(text)
    if len(matches) != 1:
        # Fail closed on missing or ambiguous multi-number cited strings (e.g. "100-200")
        return None
    cleaned = matches[0].replace(",", "")
    try:
        num = float(cleaned)
    except ValueError:
        return None
    return num if math.isfinite(num) else None


def _collect_evidence_numbers(evidence: EvidenceRecord, linked_facts: list[FactItem]) -> list[float]:
    nums = extract_numbers_from_text(evidence.excerpt)
    if evidence.title:
        nums.extend(extract_numbers_from_text(evidence.title))
    for fact in linked_facts:
        if fact.value is None:
            continue
        if isinstance(fact.value, (int, float)) and not isinstance(fact.value, bool):
            val = float(fact.value)
            if math.isfinite(val):
                nums.append(val)
        else:
            nums.extend(extract_numbers_from_text(str(fact.value)))
    return nums


def _number_matches_any(target: float, candidates: list[float]) -> bool:
    for cand in candidates:
        if math.isclose(target, cand, rel_tol=1e-4, abs_tol=1e-4):
            return True
    return False


def _content_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in _WORD_RE.findall(text.lower())
        if tok not in _STOPWORDS and not tok.isdigit()
    }


def _check_entity_and_direction(
    claim_text: str,
    corpus_lower: str,
    *,
    subject_symbol: Optional[str],
    entity_aliases: dict[str, tuple[str, ...]],
    context_label: str,
) -> list[str]:
    issues: list[str] = []
    claim_lower = claim_text.lower()

    if subject_symbol and subject_symbol.upper() in entity_aliases:
        ev_sym = subject_symbol.upper()
        for other_sym, aliases in entity_aliases.items():
            if other_sym == ev_sym:
                continue
            if any(re.search(rf"\b{re.escape(alias)}\b", claim_lower) for alias in aliases):
                if not any(re.search(rf"\b{re.escape(alias)}\b", corpus_lower) for alias in aliases):
                    issues.append(
                        f"ENTITY_CONTRADICTION: {context_label} references '{other_sym}' not present in cited evidence"
                    )

    claim_words = set(_WORD_RE.findall(claim_lower))
    corpus_words = set(_WORD_RE.findall(corpus_lower))
    for pos_words, neg_words in _OPPOSITE_DIRECTIONS:
        claim_pos = claim_words & pos_words
        claim_neg = claim_words & neg_words
        corp_pos = corpus_words & pos_words
        corp_neg = corpus_words & neg_words
        if claim_pos and corp_neg and not (claim_pos & corpus_words):
            issues.append(
                f"DIRECTION_CONTRADICTION: {context_label} uses {sorted(claim_pos)} while evidence states {sorted(corp_neg)}"
            )
        if claim_neg and corp_pos and not (claim_neg & corpus_words):
            issues.append(
                f"DIRECTION_CONTRADICTION: {context_label} uses {sorted(claim_neg)} while evidence states {sorted(corp_pos)}"
            )
    return issues


def check_claim_entailment(
    claim_text: str,
    evidence: EvidenceRecord,
    facts: list[FactItem] | None = None,
    *,
    watchlist: Optional[WatchlistConfig] = None,
    horizon_sessions: int = 20,
    benchmark_name: str = "NIFTY 50",
) -> tuple[bool, list[str]]:
    """Advisory deterministic entailment check; fails closed on contradiction or low overlap."""
    linked_facts = [f for f in (facts or []) if f.evidence_id == evidence.evidence_id]

    corpus_parts = [evidence.excerpt]
    if evidence.title:
        corpus_parts.append(evidence.title)
    if evidence.symbol:
        corpus_parts.append(evidence.symbol)
    for fact in linked_facts:
        corpus_parts.append(fact.metric.replace("_", " "))
        corpus_parts.append(fact.period)
        if fact.symbol:
            corpus_parts.append(fact.symbol)
        if fact.value is not None:
            corpus_parts.append(str(fact.value))
    corpus = " ".join(corpus_parts)
    corpus_lower = corpus.lower()

    entity_aliases = build_entity_aliases(watchlist)
    issues = _check_entity_and_direction(
        claim_text,
        corpus_lower,
        subject_symbol=evidence.symbol,
        entity_aliases=entity_aliases,
        context_label=f"claim for '{evidence.evidence_id}'",
    )

    # 3. Standalone numeric claim check (strip dates/quarter/index/horizon tokens first)
    strip_re = _build_date_or_code_strip_re(horizon_sessions=horizon_sessions, benchmark_name=benchmark_name)
    stripped_claim = strip_re.sub(" ", claim_text)
    claim_nums = extract_numbers_from_text(stripped_claim)
    ev_nums = _collect_evidence_numbers(evidence, linked_facts)
    for num in claim_nums:
        if not _number_matches_any(num, ev_nums):
            issues.append(
                f"CLAIM_NUMERIC_UNSUPPORTED: number {num:g} in claim not found in evidence '{evidence.evidence_id}'"
            )

    # 4. Content-token overlap check (fail closed on zero/minimal overlap)
    claim_tokens = _content_tokens(claim_text)
    corpus_tokens = _content_tokens(corpus)
    if not claim_tokens:
        issues.append("INSUFFICIENT_CLAIM_OVERLAP: claim contains no substantive tokens")
    else:
        overlap = claim_tokens & corpus_tokens
        min_required = 1 if len(claim_tokens) <= 3 else 2
        if len(overlap) < min_required and (len(overlap) / len(claim_tokens)) < 0.20:
            issues.append(
                f"INSUFFICIENT_CLAIM_OVERLAP: only {len(overlap)} overlapping keywords with '{evidence.evidence_id}'"
            )

    return len(issues) == 0, issues


def validate_citations(
    citations: list[CitationRef],
    verified_evidence: dict[str, EvidenceRecord] | Iterable[EvidenceRecord],
    facts: list[FactItem],
    *,
    strict_entailment: bool = False,
    watchlist: Optional[WatchlistConfig] = None,
    horizon_sessions: int = 20,
    benchmark_name: str = "NIFTY 50",
) -> CitationValidationResult:
    """Validate citation IDs and cited numeric values against verified evidence & facts."""
    verified_map = _normalize_verified_map(verified_evidence)
    valid_citations: list[CitationRef] = []
    rejected_citations: list[CitationRef] = []
    errors: list[str] = []
    warnings: list[str] = []
    entailment_warnings: list[str] = []

    for idx, citation in enumerate(citations):
        ev = verified_map.get(citation.evidence_id)
        if ev is None:
            msg = f"Citation[{idx}] rejected: unknown or unverified evidence_id '{citation.evidence_id}'"
            errors.append(msg)
            rejected_citations.append(citation)
            continue

        linked_facts = [f for f in facts if f.evidence_id == ev.evidence_id]
        ev_numbers = _collect_evidence_numbers(ev, linked_facts)

        numeric_failed = False
        for raw_num in citation.numeric_values_cited:
            parsed = _parse_single_cited_number(raw_num)
            if parsed is None:
                errors.append(
                    f"Citation[{idx}] ({ev.evidence_id}) rejected: ambiguous or unparseable numeric value '{raw_num}'"
                )
                numeric_failed = True
                continue
            if not _number_matches_any(parsed, ev_numbers):
                errors.append(
                    f"Citation[{idx}] ({ev.evidence_id}) rejected: cited number {raw_num!r} not grounded in excerpt or linked facts"
                )
                numeric_failed = True

        if numeric_failed:
            rejected_citations.append(citation)
            continue

        entailed, ent_issues = check_claim_entailment(
            citation.claim_text,
            ev,
            linked_facts,
            watchlist=watchlist,
            horizon_sessions=horizon_sessions,
            benchmark_name=benchmark_name,
        )
        if not entailed:
            prefixed = [f"Citation[{idx}] ({ev.evidence_id}): {issue}" for issue in ent_issues]
            has_numeric_issue = any("CLAIM_NUMERIC_UNSUPPORTED" in issue for issue in ent_issues)
            entailment_warnings.extend(prefixed)
            warnings.extend(prefixed)
            if strict_entailment or has_numeric_issue:
                errors.extend(prefixed)
                rejected_citations.append(citation)
                continue

        valid_citations.append(citation)

    return CitationValidationResult(
        is_valid=len(rejected_citations) == 0 and len(errors) == 0,
        valid_citations=valid_citations,
        rejected_citations=rejected_citations,
        errors=errors,
        warnings=warnings,
        entailment_warnings=entailment_warnings,
    )


def validate_synthesis_citations(
    synthesis: JudgeSynthesis,
    verified_evidence: dict[str, EvidenceRecord] | Iterable[EvidenceRecord],
    facts: list[FactItem],
    *,
    watchlist: Optional[WatchlistConfig] = None,
    horizon_sessions: int = 20,
    benchmark_name: str = "NIFTY 50",
) -> tuple[bool, list[str]]:
    """Re-validate that final JudgeSynthesis cites only verified evidence & grounded claims."""
    verified_map = _normalize_verified_map(verified_evidence)
    issues: list[str] = []

    if not synthesis.evidence_ids:
        issues.append("Synthesis rejected: evidence_ids must not be empty.")
        return False, issues

    linked_records: list[EvidenceRecord] = []
    for ev_id in synthesis.evidence_ids:
        rec = verified_map.get(ev_id)
        if rec is None:
            issues.append(f"Synthesis rejected: unknown or unverified evidence_id '{ev_id}'.")
        else:
            linked_records.append(rec)

    if issues:
        return False, issues

    all_numbers: list[float] = []
    corpus_parts: list[str] = []
    for rec in linked_records:
        rec_facts = [f for f in facts if f.evidence_id == rec.evidence_id]
        all_numbers.extend(_collect_evidence_numbers(rec, rec_facts))
        corpus_parts.append(rec.excerpt)
        if rec.title:
            corpus_parts.append(rec.title)
        if rec.symbol:
            corpus_parts.append(rec.symbol)
        for fact in rec_facts:
            corpus_parts.extend([fact.metric.replace("_", " "), fact.period])
    corpus_lower = " ".join(corpus_parts).lower()

    strip_re = _build_date_or_code_strip_re(horizon_sessions=horizon_sessions, benchmark_name=benchmark_name)
    numeric_fields: list[tuple[str, str]] = [
        ("strongest_bull", synthesis.strongest_bull),
        ("strongest_bear", synthesis.strongest_bear),
        ("plain_language_thesis", synthesis.plain_language_thesis),
        ("top_risk", synthesis.top_risk),
    ]
    for idx, item in enumerate(synthesis.resolved_disagreements):
        numeric_fields.append((f"resolved_disagreements[{idx}]", item))
    for idx, item in enumerate(synthesis.open_uncertainties):
        numeric_fields.append((f"open_uncertainties[{idx}]", item))
    for idx, item in enumerate(synthesis.change_triggers):
        numeric_fields.append((f"change_triggers[{idx}]", item))

    for field_name, text in numeric_fields:
        cleaned = strip_re.sub(" ", text)
        for num in extract_numbers_from_text(cleaned):
            if not _number_matches_any(num, all_numbers):
                issues.append(
                    f"Synthesis numeric mismatch in {field_name}: {num:g} not grounded in cited evidence {synthesis.evidence_ids}."
                )

    entity_aliases = build_entity_aliases(watchlist)
    factual_fields: list[tuple[str, str]] = [
        ("strongest_bull", synthesis.strongest_bull),
        ("strongest_bear", synthesis.strongest_bear),
        ("plain_language_thesis", synthesis.plain_language_thesis),
        ("top_risk", synthesis.top_risk),
        *[
            (f"resolved_disagreements[{idx}]", item)
            for idx, item in enumerate(synthesis.resolved_disagreements)
        ],
    ]
    for field_name, text in factual_fields:
        issues.extend(
            _check_entity_and_direction(
                text,
                corpus_lower,
                subject_symbol=synthesis.symbol,
                entity_aliases=entity_aliases,
                context_label=f"synthesis.{field_name}",
            )
        )

    return len(issues) == 0, issues
