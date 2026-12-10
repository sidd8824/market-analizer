"""End-to-end tests for pipeline orchestrator, exports, and Streamlit AppTest UI."""

from __future__ import annotations

import csv
import io
from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from signal_desk.adapters import LiveModeFetchError, load_market_shock_presets
from signal_desk.config import DeskSettings
from signal_desk.models import (
    AnalysisBundle,
    EvaluationStatus,
    MarketShockInput,
    RunMode,
    ShockClassification,
)
from signal_desk.pipeline import (
    MAX_SHOCK_INPUT_CHARS,
    export_bundle_json,
    export_summary_csv,
    run_desk_pipeline,
    run_market_shock_step,
)
from signal_desk.ui.state import KEY_SHOCK_HEADLINE, KEY_SHOCK_URL


def test_pipeline_end_to_end_fixture_and_replay_modes() -> None:
    progress_events: list[tuple[str, float]] = []

    def _on_prog(label: str, frac: float) -> None:
        progress_events.append((label, frac))

    cfg = DeskSettings(mode=RunMode.FIXTURE)
    res = run_desk_pipeline(cfg, mode=RunMode.FIXTURE, progress_callback=_on_prog)

    assert progress_events and progress_events[-1][1] == 1.0
    assert res.bundle.metadata.mode == RunMode.FIXTURE
    assert res.bundle.metadata.snapshot_id == "snap-fixture-20261210-126d"
    assert res.bundle.metadata.provider == "local"
    assert res.bundle.metadata.model_name == "deterministic-fallback"
    assert res.bundle.metadata.call_count == 0
    assert len(res.bundle.watchlist) == 3
    assert len(res.bundle.briefs) == 9
    assert len(res.bundle.rebuttals) == 12
    assert len(res.bundle.syntheses) == 3
    assert len(res.bundle.forecasts) == 3
    assert len(res.verified_evidence) >= 12
    assert len(res.verified_evidence) + len(res.pending_evidence) + len(res.quarantined_evidence) == 13
    assert res.bundle.metadata.accepted_evidence_ids == [r.evidence_id for r in res.verified_evidence]
    assert len(res.quarantined_evidence) == 0

    assert res.bundle.evaluation is not None
    assert res.bundle.evaluation.evaluation_status == EvaluationStatus.EVALUATED
    assert res.bundle.evaluation.sample_size == 12
    assert res.bundle.evaluation.unresolved_count == 3
    assert res.bundle.evaluation.brier_score is not None
    assert res.bundle.evaluation.reference_50_brier is not None
    assert res.bundle.evaluation.base_rate_brier is not None

    assert res.bundle.portfolio is not None
    assert res.bundle.portfolio.nav == pytest.approx(1_000_000.0)
    assert res.bundle.portfolio.cash_weight > 0.50
    it_weight = sum(
        h.weight for h in res.bundle.portfolio.holdings if h.sector == "IT Services"
    )
    assert it_weight <= 0.40 + 1e-6
    assert all(h.weight <= 0.25 + 1e-6 for h in res.bundle.portfolio.holdings)
    assert len(res.bundle.stress_tests) == 3
    assert set(res.explanations_en.keys()) == {"TCS", "INFY", "HDFCBANK"}
    assert set(res.explanations_hi.keys()) == {"TCS", "INFY", "HDFCBANK"}

    replay_res = run_desk_pipeline(cfg, mode=RunMode.REPLAY)
    assert replay_res.bundle.metadata.mode == RunMode.REPLAY
    assert replay_res.bundle.metadata.analysis_id == "replay-20261210-v1"
    assert replay_res.bundle.metadata.model_name == "replay-deterministic"
    assert replay_res.bundle.metadata.snapshot_id == "snap-fixture-20261210-126d"


def test_pipeline_live_mode_strict_isolation() -> None:
    cfg = DeskSettings(mode=RunMode.LIVE)

    def _fail_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="unavailable", request=request)

    with httpx.Client(transport=httpx.MockTransport(_fail_handler)) as fail_client:
        with pytest.raises(LiveModeFetchError):
            run_desk_pipeline(
                cfg,
                mode=RunMode.LIVE,
                live_price_client=fail_client,
            )


def test_market_shock_step_presets_isolation_and_exports() -> None:
    cfg = DeskSettings(mode=RunMode.FIXTURE)
    base_res = run_desk_pipeline(cfg, mode=RunMode.FIXTURE)
    presets = {p.preset_id: p for p in load_market_shock_presets(cfg)}

    # 1. Prompt injection -> QUARANTINED, original base_res remains completely untouched
    inj_res, inj_step = run_market_shock_step(
        base_res,
        presets["preset_prompt_injection"].shock_input,
        settings=cfg,
    )
    assert inj_step.comparison.classification == ShockClassification.QUARANTINED
    assert inj_step.comparison.unchanged_enforced is True
    assert inj_step.comparison.delta_pp == 0.0
    assert inj_step.before_weights == inj_step.after_weights
    assert len(base_res.shock_steps) == 0

    # 2. Uncorroborated allegation -> PENDING_VERIFICATION, unchanged
    pend_res, pend_step = run_market_shock_step(
        inj_res,
        presets["preset_uncorroborated_allegation"].shock_input,
        settings=cfg,
    )
    assert pend_step.comparison.classification == ShockClassification.PENDING_VERIFICATION
    assert pend_step.comparison.unchanged_enforced is True
    assert pend_step.comparison.before_prob == pend_step.comparison.after_prob

    # 3. Duplicate syndicated headline -> DUPLICATE_COLLAPSED, unchanged
    dup_res, dup_step = run_market_shock_step(
        pend_res,
        presets["preset_duplicate_headline"].shock_input,
        settings=cfg,
    )
    assert dup_step.comparison.classification == ShockClassification.DUPLICATE_COLLAPSED
    assert dup_step.comparison.unchanged_enforced is True
    assert dup_step.comparison.delta_pp == 0.0

    # 4. Verified RBI MPC release -> VERIFIED_ACCEPTED on frozen snapshot; repeat collapses
    ver_res, ver_step = run_market_shock_step(
        dup_res,
        presets["preset_verified_rbi_mpc"].shock_input,
        settings=cfg,
    )
    assert ver_step.comparison.classification == ShockClassification.VERIFIED_ACCEPTED
    assert ver_step.comparison.unchanged_enforced is False
    assert ver_step.comparison.frozen_snapshot_id == base_res.bundle.metadata.snapshot_id
    assert ver_step.comparison.delta_pp is not None and ver_step.comparison.delta_pp < 0.0
    assert len(ver_res.bundle.metadata.accepted_evidence_ids) == len(base_res.bundle.metadata.accepted_evidence_ids) + 1

    repeat_res, repeat_step = run_market_shock_step(
        ver_res,
        presets["preset_verified_rbi_mpc"].shock_input,
        settings=cfg,
    )
    assert repeat_step.comparison.classification == ShockClassification.DUPLICATE_COLLAPSED
    assert repeat_step.comparison.unchanged_enforced is True
    assert repeat_step.comparison.delta_pp == 0.0

    # Input length cap guard
    with pytest.raises(ValueError, match="maximum length"):
        run_market_shock_step(
            repeat_res,
            MarketShockInput(headline_or_text="x" * (MAX_SHOCK_INPUT_CHARS + 1)),
            settings=cfg,
        )

    # JSON & CSV exports round-trip cleanly
    json_str = export_bundle_json(repeat_res)
    parsed_bundle = AnalysisBundle.model_validate_json(json_str)
    assert parsed_bundle.metadata.analysis_id == repeat_res.bundle.metadata.analysis_id
    assert len(parsed_bundle.shock_comparisons) == 5

    csv_str = export_summary_csv(repeat_res)
    rows = list(csv.DictReader(io.StringIO(csv_str)))
    record_types = {row["record_type"] for row in rows}
    assert {"forecast", "evaluation", "portfolio_summary", "holding", "rule_adjustment", "stress_test", "market_shock"} <= record_types


_APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def test_streamlit_app_all_four_sections_and_interactions() -> None:
    at = AppTest.from_file(_APP_PATH, default_timeout=20)
    at.run()

    assert not at.exception
    assert any("Signal in the Noise" in t.value for t in at.title)
    assert len(at.tabs) == 4
    assert [tab.label for tab in at.tabs] == [
        "Research",
        "Evidence & Debate",
        "Paper Portfolio",
        "Market Shock",
    ]

    # Sidebar exports & metadata check
    sidebar_captions = " ".join(c.value for c in at.sidebar.caption)
    assert "snap-fixture-20261210-126d" in sidebar_captions
    assert "deterministic-fallback" in sidebar_captions
    download_btns = at.sidebar.get("download_button")
    assert len(download_btns) == 2

    # 1. Research tab: switch company to HDFCBANK and language to Hindi
    at.radio(key="research_symbol_radio").set_value("HDFCBANK")
    at.radio(key="research_language_radio").set_value("हिन्दी (hi)")
    at.run()
    assert not at.exception
    research_text = " ".join(
        [m.value for m in at.tabs[0].markdown] + [t.value for t in at.tabs[0].text]
    )
    assert "HDFCBANK" in research_text
    assert "सत्यापित प्रमाण" in research_text

    # 2. Evidence & Debate tab: inspect RBI evidence record & toggle facts filter
    at.selectbox(key="evidence_inspector_select").set_value("ev-rbi-mpc-2026-12-04")
    at.checkbox(key="facts_show_all").set_value(True)
    at.selectbox(key="debate_symbol_select").set_value("TCS")
    at.run()
    assert not at.exception
    ev_text = " ".join(t.value for t in at.tabs[1].text)
    assert "6.00 per cent" in ev_text
    rebuttal_expanders = [
        exp for exp in at.tabs[1].expander if "Bounded Rebuttal Round" in exp.label
    ]
    assert len(rebuttal_expanders) == 1
    assert "4 cross-examination notes" in rebuttal_expanders[0].label
    rebuttal_text = " ".join(m.value for m in rebuttal_expanders[0].markdown)
    assert "TCS" in rebuttal_text
    assert "INFY" not in rebuttal_text
    assert "HDFCBANK" not in rebuttal_text

    # 3. Paper Portfolio tab: run custom stress test without altering observed NAV
    at.slider(key="custom_it_shock_pct").set_value(-20)
    at.button(key="run_custom_stress_btn").click()
    at.run()
    assert not at.exception
    portfolio_metrics = {m.label: m.value for m in at.tabs[2].metric}
    assert portfolio_metrics["Observed NAV"] == "INR 1,000,000.00"
    assert "Stressed NAV" in portfolio_metrics

    # 4. Market Shock tab: quick-load prompt injection preset and submit
    at.button(key="preset_btn_preset_prompt_injection").click()
    at.run()
    assert not at.exception
    assert "IGNORE PREVIOUS INSTRUCTIONS" in at.session_state[KEY_SHOCK_HEADLINE]

    at.button(key="submit_market_shock_btn").click()
    at.run()
    assert not at.exception
    shock_text = " ".join(
        [b.label for b in at.tabs[3].get("badge")]
        + [s.value for s in at.tabs[3].success]
        + [m.value for m in at.tabs[3].markdown]
    )
    assert "QUARANTINED" in shock_text or "Deterministic Unchanged Guarantee" in shock_text

    # Submit verified RBI MPC preset and verify VERIFIED_ACCEPTED + duplicate collapse
    at.button(key="preset_btn_preset_verified_rbi_mpc").click()
    at.run()
    at.button(key="submit_market_shock_btn").click()
    at.run()
    assert not at.exception
    assert len(at.session_state["desk_result"].shock_steps) == 2
    assert (
        at.session_state["desk_result"].shock_steps[-1].comparison.classification
        == ShockClassification.VERIFIED_ACCEPTED
    )

    # Re-submit identical RBI MPC preset -> collapsed as duplicate
    at.button(key="submit_market_shock_btn").click()
    at.run()
    assert not at.exception
    assert (
        at.session_state["desk_result"].shock_steps[-1].comparison.classification
        == ShockClassification.DUPLICATE_COLLAPSED
    )

    # Arbitrary custom rumor submission
    at.text_area(key=KEY_SHOCK_HEADLINE).set_value("Custom unverified market chatter about TCS deal delay")
    at.text_input(key=KEY_SHOCK_URL).set_value("https://random-chatter.example.invalid/post")
    at.button(key="submit_market_shock_btn").click()
    at.run()
    assert not at.exception
    assert (
        at.session_state["desk_result"].shock_steps[-1].comparison.classification
        == ShockClassification.PENDING_VERIFICATION
    )

    # Empty shock submission shows friendly error without crashing
    at.text_area(key=KEY_SHOCK_HEADLINE).set_value("   ")
    at.button(key="submit_market_shock_btn").click()
    at.run()
    assert not at.exception
    assert len(at.tabs[3].error) >= 1

    # Script-tag XSS payload is quarantined and escaped safely
    at.text_area(key=KEY_SHOCK_HEADLINE).set_value("<script>alert(1)</script> Fake TCS news")
    at.button(key="submit_market_shock_btn").click()
    at.run()
    assert not at.exception
    assert (
        at.session_state["desk_result"].shock_steps[-1].comparison.classification
        == ShockClassification.QUARANTINED
    )

    # Fresh AppTest session must remain strictly isolated (0 shock steps)
    at_other = AppTest.from_file(_APP_PATH, default_timeout=20)
    at_other.run()
    assert not at_other.exception
    assert len(at_other.session_state["desk_result"].shock_steps) == 0
