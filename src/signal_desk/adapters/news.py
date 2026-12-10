"""News/headline fixtures, market shock presets, and syndicated deduplication."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Optional

from pydantic import Field

from signal_desk.config import DeskSettings, get_settings
from signal_desk.models import DeskModel, EvidenceRecord, MarketShockInput, SourceType

_WIRE_PREFIX_RE = re.compile(
    r"^\s*(update|breaking|alert|exclusive|reuters|pti|syndicated)\s*[:\-–]\s*",
    re.IGNORECASE,
)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]+")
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
        "have",
        "in",
        "is",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "was",
        "were",
        "will",
        "with",
    }
)


class MarketShockPreset(DeskModel):
    """Curated Market Shock demonstration preset wrapping a validated MarketShockInput."""

    preset_id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    description: str = Field(min_length=1)
    expected_classification: str = Field(min_length=1)
    is_synthetic: bool = False
    shock_input: MarketShockInput


def normalize_text_tokens(text: str) -> list[str]:
    """Normalize headline/body text into canonical tokens for syndicated deduplication."""
    stripped = _WIRE_PREFIX_RE.sub("", text or "")
    lowered = stripped.lower().replace("'s", " ")
    alnum = _NON_ALNUM_RE.sub(" ", lowered)
    return [tok for tok in alnum.split() if tok and tok not in _STOPWORDS]


def _token_signature(record: EvidenceRecord) -> tuple[frozenset[str], str]:
    combined = f"{record.title or ''} {record.excerpt}".strip()
    tokens = normalize_text_tokens(combined)
    canonical_str = " ".join(tokens)
    return frozenset(tokens), canonical_str


def _jaccard_similarity(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    union_len = len(a | b)
    if union_len == 0:
        return 0.0
    return len(a & b) / union_len


def _same_entity_bucket(a: EvidenceRecord, b: EvidenceRecord) -> bool:
    if a.symbol and b.symbol:
        return a.symbol.upper() == b.symbol.upper()
    if a.scope and b.scope:
        return a.scope.upper() == b.scope.upper()
    return True


def _make_dedup_group_id(canonical_text: str, symbol_or_scope: Optional[str]) -> str:
    seed = f"{(symbol_or_scope or 'global').upper()}::{canonical_text}"
    return f"dedup-{hashlib.sha256(seed.encode('utf-8')).hexdigest()[:12]}"


def deduplicate_evidence_records(
    records: list[EvidenceRecord],
    *,
    similarity_threshold: float = 0.70,
) -> list[EvidenceRecord]:
    """Group syndicated near-duplicate EvidenceRecords under a shared dedup_group_id."""
    if not records:
        return []

    clusters: list[tuple[EvidenceRecord, frozenset[str], str]] = []
    deduped: list[EvidenceRecord] = []

    for rec in records:
        tokens, canonical_str = _token_signature(rec)
        matched_group_id: Optional[str] = None

        for anchor_rec, anchor_tokens, anchor_canonical in clusters:
            if not _same_entity_bucket(rec, anchor_rec):
                continue
            if canonical_str == anchor_canonical or (
                _jaccard_similarity(tokens, anchor_tokens) >= similarity_threshold
            ):
                matched_group_id = anchor_rec.dedup_group_id
                break

        if matched_group_id is None:
            group_id = rec.dedup_group_id or _make_dedup_group_id(
                canonical_str,
                rec.symbol or rec.scope,
            )
            updated = rec.model_copy(update={"dedup_group_id": group_id})
            clusters.append((updated, tokens, canonical_str))
            deduped.append(updated)
        else:
            deduped.append(rec.model_copy(update={"dedup_group_id": matched_group_id}))

    return deduped


def count_unique_sources(
    records: list[EvidenceRecord],
    *,
    similarity_threshold: float = 0.70,
) -> int:
    """Count unique underlying evidence groups after collapsing syndicated duplicates."""
    grouped = deduplicate_evidence_records(records, similarity_threshold=similarity_threshold)
    return len({r.dedup_group_id for r in grouped if r.dedup_group_id})


def load_fixture_news(settings: Optional[DeskSettings] = None) -> list[EvidenceRecord]:
    """Load curated news EvidenceRecords from fixtures and apply syndicated deduplication."""
    cfg = settings or get_settings()
    evidences_path = cfg.resolve_path(cfg.fixture_dir) / "evidences.json"
    raw_evidences = json.loads(evidences_path.read_text(encoding="utf-8"))
    news_records = [
        EvidenceRecord.model_validate(item)
        for item in raw_evidences
        if item.get("source_type") == SourceType.NEWS.value
    ]
    return deduplicate_evidence_records(news_records)


def load_market_shock_presets(
    settings: Optional[DeskSettings] = None,
) -> list[MarketShockPreset]:
    """Load the 4 Market Shock demonstration presets from data/fixtures/market_shock_presets.json."""
    cfg = settings or get_settings()
    presets_path = cfg.resolve_path(cfg.fixture_dir) / "market_shock_presets.json"
    raw_presets = json.loads(presets_path.read_text(encoding="utf-8"))
    return [MarketShockPreset.model_validate(item) for item in raw_presets]
