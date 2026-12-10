"""Strict per-viewer Streamlit session_state management for Signal in the Noise."""

from __future__ import annotations

from typing import Any, Callable, Optional

import streamlit as st

from signal_desk.adapters import LiveModeFetchError, MarketShockPreset
from signal_desk.config import DeskSettings, get_settings
from signal_desk.models import MarketShockInput, RunMode
from signal_desk.pipeline import (
    MAX_SHOCK_INPUT_CHARS,
    DeskPipelineResult,
    ShockStepRecord,
    run_desk_pipeline,
    run_market_shock_step,
)

KEY_RESULT = "desk_result"
KEY_MODE = "desk_mode"
KEY_SYMBOL = "selected_symbol"
KEY_LANGUAGE = "desk_language"
KEY_EVIDENCE_ID = "selected_evidence_id"
KEY_LAST_ERROR = "desk_last_error"
KEY_LAST_SHOCK_ERROR = "shock_last_error"

KEY_SHOCK_HEADLINE = "shock_headline_input"
KEY_SHOCK_URL = "shock_source_url_input"
KEY_SHOCK_SYMBOL = "shock_symbol_input"
KEY_SHOCK_PRESET_ID = "shock_preset_id"
KEY_SHOCK_PRESET_TEXT = "shock_preset_raw_text"
KEY_SHOCK_PRESET_PUB = "shock_preset_publisher"
KEY_SHOCK_PRESET_TS = "shock_preset_published_at"

KEY_CUSTOM_IT_SHOCK = "custom_it_shock_pct"
KEY_CUSTOM_FIN_SHOCK = "custom_fin_shock_pct"
KEY_CUSTOM_STRESS_RESULT = "custom_stress_result"

MODE_LABELS: dict[RunMode, str] = {
    RunMode.FIXTURE: "Fixture (Offline)",
    RunMode.REPLAY: "Replay",
    RunMode.LIVE: "Live (Personal Research Only)",
}

_LABEL_TO_MODE: dict[str, RunMode] = {label: mode for mode, label in MODE_LABELS.items()}


def mode_from_label(label: str) -> RunMode:
    """Resolve UI mode label back into RunMode."""
    return _LABEL_TO_MODE.get(label, RunMode.FIXTURE)


def _init_defaults(settings: DeskSettings) -> None:
    default_sym = settings.watchlist.symbols[0] if settings.watchlist.symbols else ""
    defaults: dict[str, Any] = {
        KEY_MODE: settings.mode.value,
        KEY_SYMBOL: default_sym,
        KEY_LANGUAGE: "en",
        KEY_EVIDENCE_ID: None,
        KEY_LAST_ERROR: None,
        KEY_LAST_SHOCK_ERROR: None,
        KEY_SHOCK_HEADLINE: "",
        KEY_SHOCK_URL: "",
        KEY_SHOCK_SYMBOL: "(Auto / Active Symbol)",
        KEY_SHOCK_PRESET_ID: None,
        KEY_SHOCK_PRESET_TEXT: "",
        KEY_SHOCK_PRESET_PUB: None,
        KEY_SHOCK_PRESET_TS: None,
        KEY_CUSTOM_IT_SHOCK: -15,
        KEY_CUSTOM_FIN_SHOCK: -12,
        KEY_CUSTOM_STRESS_RESULT: None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def ensure_session_initialized(settings: Optional[DeskSettings] = None) -> DeskPipelineResult | None:
    """Initialize per-session defaults and run configured mode baseline once if needed."""
    cfg = settings or get_settings()
    _init_defaults(cfg)
    if KEY_RESULT not in st.session_state or st.session_state[KEY_RESULT] is None:
        return run_analysis_into_session(cfg.mode, settings=cfg)
    return st.session_state[KEY_RESULT]


def run_analysis_into_session(
    mode: RunMode,
    *,
    settings: Optional[DeskSettings] = None,
    progress_callback: Optional[Callable[[str, float], None]] = None,
) -> Optional[DeskPipelineResult]:
    """Execute pipeline for the chosen mode and store result strictly in st.session_state."""
    cfg = settings or get_settings()
    _init_defaults(cfg)
    st.session_state[KEY_MODE] = mode.value
    st.session_state[KEY_LAST_ERROR] = None
    st.session_state[KEY_LAST_SHOCK_ERROR] = None
    st.session_state[KEY_CUSTOM_STRESS_RESULT] = None

    try:
        result = run_desk_pipeline(
            cfg,
            mode=mode,
            progress_callback=progress_callback,
        )
    except LiveModeFetchError as exc:
        st.session_state[KEY_LAST_ERROR] = (
            f"Live data fetch failed (strict isolation: no offline fixture fallback was mixed in). "
            f"Details: {exc}"
        )
        return st.session_state.get(KEY_RESULT)
    except Exception as exc:  # noqa: BLE001
        st.session_state[KEY_LAST_ERROR] = f"Analysis run failed safely: {exc}"
        return st.session_state.get(KEY_RESULT)

    st.session_state[KEY_RESULT] = result
    if result.all_seen_evidence:
        current_ev = st.session_state.get(KEY_EVIDENCE_ID)
        valid_ids = {rec.evidence_id for rec in result.all_seen_evidence}
        if current_ev not in valid_ids:
            st.session_state[KEY_EVIDENCE_ID] = result.all_seen_evidence[0].evidence_id
    return result


def load_preset_into_form(preset: MarketShockPreset) -> None:
    """Populate Market Shock form widgets in st.session_state from a curated preset."""
    shock = preset.shock_input
    st.session_state[KEY_SHOCK_HEADLINE] = shock.headline_or_text
    st.session_state[KEY_SHOCK_URL] = shock.source_url or ""
    st.session_state[KEY_SHOCK_SYMBOL] = shock.symbol if shock.symbol else "(Auto / Active Symbol)"
    st.session_state[KEY_SHOCK_PRESET_ID] = preset.preset_id
    st.session_state[KEY_SHOCK_PRESET_TEXT] = shock.headline_or_text
    st.session_state[KEY_SHOCK_PRESET_PUB] = shock.publisher
    st.session_state[KEY_SHOCK_PRESET_TS] = (
        shock.published_at.isoformat()
        if hasattr(shock.published_at, "isoformat")
        else shock.published_at
    )
    st.session_state[KEY_LAST_SHOCK_ERROR] = None


def submit_shock_into_session(
    headline_or_text: str,
    source_url: Optional[str],
    symbol_choice: Optional[str],
    *,
    settings: Optional[DeskSettings] = None,
) -> tuple[Optional[ShockStepRecord], Optional[str]]:
    """Validate and apply a Market Shock inside the active viewer session only."""
    result: Optional[DeskPipelineResult] = st.session_state.get(KEY_RESULT)
    if result is None:
        msg = "Run an initial analysis before submitting a Market Shock."
        st.session_state[KEY_LAST_SHOCK_ERROR] = msg
        return None, msg

    cleaned_text = (headline_or_text or "").strip()
    if not cleaned_text:
        msg = "Please enter a headline, filing excerpt, or claim text before submitting."
        st.session_state[KEY_LAST_SHOCK_ERROR] = msg
        return None, msg

    cfg = settings or get_settings()
    max_chars = cfg.max_shock_input_chars
    if len(cleaned_text) > max_chars:
        msg = (
            f"Submission exceeds the {max_chars}-character safety cap "
            f"({len(cleaned_text)} characters entered)."
        )
        st.session_state[KEY_LAST_SHOCK_ERROR] = msg
        return None, msg

    preset_raw = (st.session_state.get(KEY_SHOCK_PRESET_TEXT) or "").strip()
    is_unmodified_preset = bool(
        st.session_state.get(KEY_SHOCK_PRESET_ID) and preset_raw == cleaned_text
    )

    resolved_symbol = (
        None
        if not symbol_choice or symbol_choice.startswith("(Auto")
        else symbol_choice.strip().upper()
    )
    fallback_sym = result.bundle.watchlist[0].symbol if result.bundle.watchlist else None
    active_symbol = st.session_state.get(KEY_SYMBOL) or fallback_sym

    shock_input = MarketShockInput(
        headline_or_text=cleaned_text,
        source_url=(source_url or "").strip() or None,
        symbol=resolved_symbol,
        is_preset=is_unmodified_preset,
        preset_id=st.session_state.get(KEY_SHOCK_PRESET_ID) if is_unmodified_preset else None,
        publisher=st.session_state.get(KEY_SHOCK_PRESET_PUB) if is_unmodified_preset else None,
        published_at=st.session_state.get(KEY_SHOCK_PRESET_TS) if is_unmodified_preset else None,
    )

    try:
        updated_result, step = run_market_shock_step(
            result=result,
            shock_input=shock_input,
            target_symbol=active_symbol,
            settings=settings,
        )
    except Exception as exc:  # noqa: BLE001
        msg = f"Could not evaluate Market Shock: {exc}"
        st.session_state[KEY_LAST_SHOCK_ERROR] = msg
        return None, msg

    st.session_state[KEY_RESULT] = updated_result
    st.session_state[KEY_LAST_SHOCK_ERROR] = None
    st.session_state[KEY_CUSTOM_STRESS_RESULT] = None
    return step, None


def reset_session_state(settings: Optional[DeskSettings] = None) -> DeskPipelineResult | None:
    """Clear current session state and re-initialize an isolated offline fixture run."""
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    return ensure_session_initialized(settings=settings)
