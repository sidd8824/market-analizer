"""Ingestion verification gate and citation validation."""

from signal_desk.ingestion.citation_validator import (
    CitationValidationResult,
    check_claim_entailment,
    extract_numbers_from_text,
    validate_citations,
    validate_synthesis_citations,
)
from signal_desk.ingestion.verifier import (
    classify_shock_input,
    compute_content_hash,
    detect_prompt_injection,
    extract_domain,
    ingest_and_verify,
    is_near_duplicate,
    is_trusted_domain,
    normalize_text_for_dedup,
    sanitize_external_text,
)

__all__ = [
    "CitationValidationResult",
    "check_claim_entailment",
    "classify_shock_input",
    "compute_content_hash",
    "detect_prompt_injection",
    "extract_domain",
    "extract_numbers_from_text",
    "ingest_and_verify",
    "is_near_duplicate",
    "is_trusted_domain",
    "normalize_text_for_dedup",
    "sanitize_external_text",
    "validate_citations",
    "validate_synthesis_citations",
]
