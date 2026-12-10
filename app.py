"""Streamlit entrypoint for Signal in the Noise — AI Equity Research Desk."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from signal_desk.config import get_settings
from signal_desk.ui import render_dashboard


def main() -> None:
    """Configure Streamlit page metadata and render the research desk dashboard."""
    st.set_page_config(
        page_title="Signal in the Noise — AI Equity Research Desk",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    settings = get_settings()
    render_dashboard(settings=settings)


if __name__ == "__main__":
    main()
