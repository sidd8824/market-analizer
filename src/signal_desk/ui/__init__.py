"""Streamlit UI state management and dashboard section renderers."""

from signal_desk.ui.sections import render_dashboard
from signal_desk.ui.state import (
    MODE_LABELS,
    ensure_session_initialized,
    load_preset_into_form,
    mode_from_label,
    reset_session_state,
    run_analysis_into_session,
    submit_shock_into_session,
)

__all__ = [
    "MODE_LABELS",
    "ensure_session_initialized",
    "load_preset_into_form",
    "mode_from_label",
    "render_dashboard",
    "reset_session_state",
    "run_analysis_into_session",
    "submit_shock_into_session",
]
