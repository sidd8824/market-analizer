"""Streamlit dashboard sections for Research, Evidence & Debate, Portfolio, and Market Shock."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Optional

import altair as alt
import pandas as pd
import streamlit as st

from signal_desk.adapters import MarketShockPreset, PriceSnapshot, load_market_shock_presets
from signal_desk.config import DeskSettings, get_settings
from signal_desk.ingestion import is_trusted_domain, sanitize_external_text
from signal_desk.models import (
    AssetSpec,
    EvaluationStatus,
    EvaluationSummary,
    EvidenceRecord,
    FreshnessStatus,
    RunMode,
    ShockClassification,
    StressShock,
    VerificationStatus,
)
from signal_desk.pipeline import (
    MAX_SHOCK_INPUT_CHARS,
    MAX_SHOCKS_PER_SESSION,
    DeskPipelineResult,
    ShockStepRecord,
    export_bundle_json,
    export_summary_csv,
)
from signal_desk.portfolio import compute_holding_stress_breakdown, run_stress_test
from signal_desk.ui.state import (
    KEY_CUSTOM_FIN_SHOCK,
    KEY_CUSTOM_IT_SHOCK,
    KEY_CUSTOM_STRESS_RESULT,
    KEY_EVIDENCE_ID,
    KEY_LANGUAGE,
    KEY_LAST_ERROR,
    KEY_LAST_SHOCK_ERROR,
    KEY_MODE,
    KEY_RESULT,
    KEY_SHOCK_HEADLINE,
    KEY_SHOCK_SYMBOL,
    KEY_SHOCK_URL,
    KEY_SYMBOL,
    MODE_LABELS,
    ensure_session_initialized,
    load_preset_into_form,
    mode_from_label,
    reset_session_state,
    run_analysis_into_session,
    submit_shock_into_session,
)

DISCLAIMER_TEXT = (
    "Educational Research & INR Paper-Portfolio Simulation Only: No brokerage integration, "
    "no real-money trading, no SEBI-registered investment advice, no buy/sell recommendations, "
    "and no promised or guaranteed returns."
)


def _freshness_badge(status: FreshnessStatus) -> tuple[str, str]:
    if status == FreshnessStatus.FRESH:
        return "FRESH", "green"
    if status == FreshnessStatus.DELAYED:
        return "DELAYED", "orange"
    if status == FreshnessStatus.STALE:
        return "STALE", "red"
    return "UNKNOWN", "gray"


def _verification_badge(status: VerificationStatus) -> tuple[str, str]:
    if status == VerificationStatus.VERIFIED:
        return "VERIFIED", "green"
    if status == VerificationStatus.PENDING_VERIFICATION:
        return "PENDING_VERIFICATION", "orange"
    return "QUARANTINED", "red"


def _shock_badge(classification: ShockClassification) -> tuple[str, str]:
    if classification == ShockClassification.VERIFIED_ACCEPTED:
        return "VERIFIED_ACCEPTED", "green"
    if classification == ShockClassification.PENDING_VERIFICATION:
        return "PENDING_VERIFICATION", "orange"
    if classification == ShockClassification.DUPLICATE_COLLAPSED:
        return "DUPLICATE_COLLAPSED", "blue"
    return "QUARANTINED", "red"


def _format_ts(ts: Any) -> str:
    if ts is None:
        return "Unknown"
    if isinstance(ts, datetime):
        return ts.strftime("%Y-%m-%d %H:%M UTC")
    return sanitize_external_text(str(ts))


def _render_sidebar(settings: DeskSettings, result: Optional[DeskPipelineResult]) -> None:
    with st.sidebar:
        st.header("Desk Controls")

        current_mode_val = st.session_state.get(KEY_MODE, RunMode.FIXTURE.value)
        try:
            current_mode = RunMode(current_mode_val)
        except ValueError:
            current_mode = RunMode.FIXTURE

        mode_options = [MODE_LABELS[RunMode.FIXTURE], MODE_LABELS[RunMode.REPLAY], MODE_LABELS[RunMode.LIVE]]
        selected_label = st.radio(
            "Execution Mode",
            options=mode_options,
            index=mode_options.index(MODE_LABELS[current_mode]),
            help="Fixture and Replay run deterministically offline. Live fetches public primary sources only and never silently mixes offline fixtures.",
        )
        chosen_mode = mode_from_label(selected_label)

        if chosen_mode == RunMode.LIVE:
            st.caption(
                "Live mode uses Yahoo Finance unofficial chart API (personal/educational research only; "
                "quotes may be delayed) plus allowlisted NSE/RBI sources."
            )

        col_run, col_reset = st.columns(2)
        with col_run:
            if st.button("Run Analysis", type="primary", use_container_width=True):
                progress_bar = st.progress(0.0, text="Starting desk pipeline...")
                status_box = st.empty()

                def _on_progress(label: str, frac: float) -> None:
                    progress_bar.progress(frac, text=label)
                    status_box.caption(label)

                run_analysis_into_session(
                    chosen_mode,
                    settings=settings,
                    progress_callback=_on_progress,
                )
                progress_bar.empty()
                status_box.empty()
                st.rerun()

        with col_reset:
            if st.button("Reset Session", use_container_width=True):
                reset_session_state(settings=settings)
                st.rerun()

        st.divider()
        st.subheader("Exports (Reproducibility)")
        if result is not None:
            meta = result.bundle.metadata
            json_payload = export_bundle_json(result)
            csv_payload = export_summary_csv(result)
            st.download_button(
                label="Download JSON",
                data=json_payload,
                file_name=f"{meta.analysis_id}.json",
                mime="application/json",
                use_container_width=True,
            )
            st.download_button(
                label="Download CSV",
                data=csv_payload,
                file_name=f"{meta.analysis_id}.csv",
                mime="text/csv",
                use_container_width=True,
            )

            st.divider()
            with st.expander("Run Metadata", expanded=True):
                st.caption(f"Analysis ID: `{meta.analysis_id}`")
                st.caption(f"Mode: `{meta.mode.value}` ({MODE_LABELS[meta.mode]})")
                st.caption(f"Model: `{meta.model_name}`")
                st.caption(f"Provider: `{meta.provider}`")
                st.caption(f"Snapshot ID: `{meta.snapshot_id}`")
                st.caption(f"LLM Calls: `{meta.call_count}` | Latency: `{meta.latency_ms:.1f} ms`")
                st.caption(f"Accepted Evidence IDs ({len(meta.accepted_evidence_ids)}):")
                st.code("\n".join(meta.accepted_evidence_ids) or "none", language=None)
        else:
            st.info("No active analysis bundle yet. Click Run Analysis.")


def _render_evaluation_panel(
    symbol: str,
    sym_eval: Optional[EvaluationSummary],
    overall_eval: Optional[EvaluationSummary],
    resolved_rows: list[Any],
    *,
    horizon_sessions: int = 20,
) -> None:
    st.markdown(f"#### Walk-Forward Calibration (Purged Non-Overlapping {horizon_sessions}-Session Windows)")
    target_eval = sym_eval or overall_eval
    if target_eval is None or target_eval.evaluation_status != EvaluationStatus.EVALUATED:
        status_label = target_eval.evaluation_status.value if target_eval else "no_forecasts"
        note_text = target_eval.notes if target_eval and target_eval.notes else "Insufficient resolved sample size."
        st.info(
            f"Evaluation status: `{status_label}` — {note_text} "
            f"(resolved={target_eval.sample_size if target_eval else 0}, "
            f"unresolved={target_eval.unresolved_count if target_eval else 0}, "
            f"abstained={target_eval.abstained_count if target_eval else 0})."
        )
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric(f"{symbol} Brier Score", f"{target_eval.brier_score:.4f}")
        c2.metric("50% Naive Reference", f"{target_eval.reference_50_brier:.4f}")
        c3.metric("Past-Only Base Rate", f"{target_eval.base_rate_brier:.4f}")
        c4.metric(
            "Sample Size",
            f"{target_eval.sample_size} resolved",
            delta=f"{target_eval.unresolved_count} open / {target_eval.abstained_count} abstained",
            delta_color="off",
        )
        st.caption(f"Date Range: {target_eval.date_range or 'N/A'} | {target_eval.notes or ''}")

    if overall_eval is not None and overall_eval.evaluation_status == EvaluationStatus.EVALUATED:
        st.caption(
            f"Watchlist combined ({overall_eval.sample_size} resolved, "
            f"{overall_eval.unresolved_count} unresolved, {overall_eval.abstained_count} abstained): "
            f"Brier={overall_eval.brier_score:.4f} vs 50% ref={overall_eval.reference_50_brier:.4f} "
            f"vs past-only base rate={overall_eval.base_rate_brier:.4f}."
        )
        if (
            overall_eval.brier_score is not None
            and overall_eval.reference_50_brier is not None
            and overall_eval.brier_score > overall_eval.reference_50_brier
        ):
            st.warning(
                f"Honest Calibration Note: Combined baseline Brier ({overall_eval.brier_score:.4f}) "
                f"is worse than the constant 50% reference ({overall_eval.reference_50_brier:.4f}) "
                f"across {overall_eval.sample_size} resolved windows—no statistical predictive edge is claimed."
            )

    if resolved_rows:
        df_wf = pd.DataFrame(
            [
                {
                    "forecast_id": r.forecast_id,
                    "start_session": str(r.start_session),
                    "end_session": str(r.end_session),
                    "probability": round(r.probability, 4) if r.probability is not None else None,
                    "past_base_rate": round(r.baseline_probability, 4) if r.baseline_probability is not None else None,
                    "excess_return": r.excess_return,
                    "outcome": r.outcome,
                    "brier_score": r.brier_score,
                    "status": r.resolution_status,
                }
                for r in resolved_rows
            ]
        )
        st.dataframe(df_wf, use_container_width=True, hide_index=True)


def _render_price_chart_and_table(
    symbol: str,
    stock_snap: Optional[PriceSnapshot],
    bench_snap: Optional[PriceSnapshot],
    *,
    bench_symbol: str = "^NSEI",
    bench_name: str = "NIFTY 50",
) -> None:
    st.markdown("#### Price Trend & Exact Tabular Data")
    if stock_snap is None or bench_snap is None:
        st.warning(f"Aligned price snapshot unavailable for {symbol} or {bench_symbol}.")
        return

    currency = stock_snap.currency
    bench_map = dict(zip(bench_snap.dates, bench_snap.closes))
    rows: list[dict[str, Any]] = []
    for idx, dt in enumerate(stock_snap.dates):
        s_close = stock_snap.closes[idx]
        b_close = bench_map.get(dt)
        rows.append(
            {
                "Date": dt.isoformat(),
                f"{symbol} Close ({currency})": round(s_close, 2),
                f"{bench_name} Close": round(b_close, 2) if b_close is not None else None,
                "Open": round(stock_snap.opens[idx], 2) if idx < len(stock_snap.opens) else None,
                "High": round(stock_snap.highs[idx], 2) if idx < len(stock_snap.highs) else None,
                "Low": round(stock_snap.lows[idx], 2) if idx < len(stock_snap.lows) else None,
                "Volume": stock_snap.volumes[idx] if idx < len(stock_snap.volumes) else None,
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        st.info("No price sessions available to plot.")
        return

    base_stock = df[f"{symbol} Close ({currency})"].iloc[0] or 1.0
    valid_bench = df[f"{bench_name} Close"].dropna()
    base_bench = valid_bench.iloc[0] if not valid_bench.empty and valid_bench.iloc[0] else 1.0

    chart_df = pd.DataFrame(
        {
            "Date": pd.to_datetime(df["Date"]),
            f"{symbol} (Base 100)": (df[f"{symbol} Close ({currency})"] / base_stock) * 100.0,
            f"{bench_name} (Base 100)": (df[f"{bench_name} Close"] / base_bench) * 100.0,
        }
    ).melt("Date", var_name="Series", value_name="Indexed Level (Base=100)")

    chart = (
        alt.Chart(chart_df)
        .mark_line(strokeWidth=2.2)
        .encode(
            x=alt.X("Date:T", title="Trading Session"),
            y=alt.Y("Indexed Level (Base=100):Q", scale=alt.Scale(zero=False)),
            color=alt.Color("Series:N"),
            tooltip=["Date:T", "Series:N", alt.Tooltip("Indexed Level (Base=100):Q", format=".2f")],
        )
        .properties(height=280)
    )
    st.altair_chart(chart, use_container_width=True)
    st.caption(
        f"Normalized Base-100 chart ({stock_snap.dates[0]} to {stock_snap.dates[-1]}, "
        f"Currency: {currency}, Source: {stock_snap.source}). Exact {currency} closing prices below:"
    )
    st.dataframe(df.iloc[::-1].reset_index(drop=True), use_container_width=True, hide_index=True)


def _render_research_tab(result: DeskPipelineResult, settings: DeskSettings) -> None:
    watchlist = result.bundle.watchlist
    symbols = [asset.symbol for asset in watchlist]
    if not symbols:
        st.info("No watchlist symbols configured.")
        return

    current_sym = st.session_state.get(KEY_SYMBOL, symbols[0])
    if current_sym not in symbols:
        current_sym = symbols[0]

    col_sym, col_lang = st.columns([2, 1])
    with col_sym:
        chosen_sym = st.radio(
            "Select Watchlist Company",
            options=symbols,
            index=symbols.index(current_sym),
            horizontal=True,
            key="research_symbol_radio",
        )
        st.session_state[KEY_SYMBOL] = chosen_sym
    with col_lang:
        lang_labels = {"en": "English (en)", "hi": "हिन्दी (hi)"}
        current_lang = st.session_state.get(KEY_LANGUAGE, "en")
        chosen_lang_label = st.radio(
            "Explanation Language",
            options=list(lang_labels.values()),
            index=0 if current_lang == "en" else 1,
            horizontal=True,
            key="research_language_radio",
        )
        lang = "hi" if chosen_lang_label == lang_labels["hi"] else "en"
        st.session_state[KEY_LANGUAGE] = lang

    asset = next(a for a in watchlist if a.symbol == chosen_sym)
    forecast = max(
        (f for f in result.bundle.forecasts if f.symbol == chosen_sym),
        key=lambda f: f.version,
    )
    bench_symbol = settings.watchlist.benchmark.symbol
    bench_name = settings.watchlist.benchmark.name
    stock_snap = result.market_context.prices.get(chosen_sym)
    bench_snap = result.market_context.prices.get(bench_symbol)
    freshness = stock_snap.freshness_status if stock_snap else FreshnessStatus.UNKNOWN
    fresh_label, fresh_color = _freshness_badge(freshness)
    mode_str = MODE_LABELS[result.bundle.metadata.mode]
    currency = stock_snap.currency if stock_snap is not None else settings.portfolio.currency

    # Status & Freshness header
    with st.container(border=True):
        top_l, top_r = st.columns([3, 2])
        with top_l:
            st.subheader(f"{asset.name} ({asset.symbol})")
            st.caption(f"Sector: {asset.sector} | Exchange: {asset.exchange} | Benchmark: {forecast.benchmark}")
        with top_r:
            st.badge(f"Data: {fresh_label}", color=fresh_color)
            st.badge(f"Mode: {mode_str}", color="blue")
            if stock_snap is not None:
                st.caption(f"Quote as of: {_format_ts(stock_snap.quote_timestamp)}")

        if stock_snap and stock_snap.delay_note:
            st.caption(sanitize_external_text(stock_snap.delay_note))

        # Forecast summary strip
        m1, m2, m3, m4 = st.columns(4)
        if stock_snap is not None:
            m1.metric(f"Latest Close ({currency})", f"{currency} {stock_snap.latest_close:,.2f}")
        else:
            m1.metric(f"Latest Close ({currency})", "Unavailable")

        prob_label = f"{forecast.horizon_sessions}-Session Outperformance Prob."
        if forecast.abstained or forecast.probability is None:
            m2.metric(prob_label, "ABSTAINED")
        else:
            m2.metric(prob_label, f"{forecast.probability * 100.0:.1f}%")

        m3.metric(
            "Baseline Reference",
            f"{forecast.baseline_probability * 100.0:.1f}%"
            if forecast.baseline_probability is not None
            else "N/A",
        )
        m4.metric("Horizon", f"{forecast.horizon_sessions} sessions")

        st.caption(
            f"Forecast Event: {forecast.event_definition} | "
            f"Window: {forecast.start_session} to {forecast.end_session or f'T+{forecast.horizon_sessions}'} | "
            f"Version: v{forecast.version} | Snapshot: `{forecast.snapshot_id}`"
        )

    if forecast.abstained:
        st.warning(f"Explicit Abstention: {forecast.abstention_reason}")

    # Beginner-friendly explanation (EN / HI preserving numbers & evidence_id verbatim)
    expl = (
        result.explanations_hi.get(chosen_sym)
        if lang == "hi"
        else result.explanations_en.get(chosen_sym)
    ) or {}

    with st.container(border=True):
        st.markdown(f"### {expl.get('headline', chosen_sym)}")
        st.write(expl.get("thesis_plain", ""))
        st.write(expl.get("why_prob_is_what_it_is", ""))
        st.warning(expl.get("top_risk_plain", ""))
        st.info(expl.get("portfolio_rule_plain", ""))
        st.caption(expl.get("uncertainty_and_disclaimer", ""))
        st.text(expl.get("citation_footer", ""))

    with st.expander("Advanced Forecast Metrics (Walk-Forward Calibration & Sample Counts)", expanded=False):
        _render_evaluation_panel(
            chosen_sym,
            result.evaluation_by_symbol.get(chosen_sym),
            result.bundle.evaluation,
            result.resolved_by_symbol.get(chosen_sym, []),
            horizon_sessions=forecast.horizon_sessions,
        )

    _render_price_chart_and_table(
        chosen_sym,
        stock_snap,
        bench_snap,
        bench_symbol=bench_symbol,
        bench_name=bench_name,
    )


def _render_evidence_and_debate_tab(result: DeskPipelineResult, settings: DeskSettings) -> None:
    st.subheader("Source Evidence, Verification Gate & Adversarial Debate")
    all_ev = result.all_seen_evidence
    verified_cnt = len(result.verified_evidence)
    pending_cnt = len(result.pending_evidence)
    quarantined_cnt = len(result.quarantined_evidence)
    dedup_groups = len({rec.dedup_group_id or rec.evidence_id for rec in all_ev})

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Items", len(all_ev))
    c2.metric("Verified", verified_cnt)
    c3.metric("Pending", pending_cnt)
    c4.metric("Quarantined", quarantined_cnt)
    c5.metric("Unique Dedup Groups", dedup_groups)

    if not all_ev:
        st.info("No evidence records loaded in this session.")
        return

    # Evidence list table + clickable inspector
    ev_rows = [
        {
            "evidence_id": rec.evidence_id,
            "symbol_or_scope": rec.symbol or rec.scope or "ALL",
            "publisher": sanitize_external_text(rec.publisher),
            "source_type": rec.source_type.value,
            "status": rec.verification_status.value,
            "dedup_group_id": rec.dedup_group_id or rec.evidence_id,
            "published_at": _format_ts(rec.published_at),
            "synthetic": rec.is_synthetic,
        }
        for rec in all_ev
    ]
    st.dataframe(pd.DataFrame(ev_rows), use_container_width=True, hide_index=True)

    # Deduplication grouping summary
    group_map: dict[str, list[EvidenceRecord]] = {}
    for rec in all_ev:
        grp = rec.dedup_group_id or rec.evidence_id
        group_map.setdefault(grp, []).append(rec)
    dup_groups = {grp: recs for grp, recs in group_map.items() if len(recs) > 1}
    if dup_groups:
        with st.expander(f"Deduplication Groups ({len(dup_groups)} multi-item group(s))", expanded=False):
            for grp, recs in dup_groups.items():
                ids_str = ", ".join(f"{r.evidence_id} ({r.verification_status.value})" for r in recs)
                st.write(f"- `{grp}`: {ids_str}")

    # Evidence Detail Drawer
    ev_ids = [rec.evidence_id for rec in all_ev]
    ev_labels = {
        rec.evidence_id: f"{rec.evidence_id} [{rec.verification_status.value}] — {sanitize_external_text(rec.title or rec.excerpt)[:70]}"
        for rec in all_ev
    }
    current_ev_id = st.session_state.get(KEY_EVIDENCE_ID)
    if current_ev_id not in ev_ids:
        current_ev_id = ev_ids[0]
        st.session_state[KEY_EVIDENCE_ID] = current_ev_id

    chosen_ev_id = st.selectbox(
        "Open Source Evidence Detail",
        options=ev_ids,
        index=ev_ids.index(current_ev_id),
        format_func=lambda eid: ev_labels[eid],
        key="evidence_inspector_select",
    )
    st.session_state[KEY_EVIDENCE_ID] = chosen_ev_id
    selected_rec = next(r for r in all_ev if r.evidence_id == chosen_ev_id)

    with st.container(border=True):
        v_label, v_color = _verification_badge(selected_rec.verification_status)
        st.markdown(f"#### Evidence Drawer: `{selected_rec.evidence_id}`")
        b_col1, b_col2 = st.columns([2, 2])
        with b_col1:
            st.badge(v_label, color=v_color)
            if selected_rec.is_synthetic:
                st.badge("SYNTHETIC TEST ITEM", color="violet")
        with b_col2:
            st.caption(
                f"Publisher: {sanitize_external_text(selected_rec.publisher)} | "
                f"Type: `{selected_rec.source_type.value}` | "
                f"Published: {_format_ts(selected_rec.published_at)}"
            )

        loc = selected_rec.locator
        st.caption(
            f"Locator — Page: `{loc.page}` | Section: `{sanitize_external_text(loc.section or 'N/A')}` | "
            f"Table: `{sanitize_external_text(loc.table or 'N/A')}` | "
            f"Row: `{sanitize_external_text(loc.row or 'N/A')}` | "
            f"Note: `{sanitize_external_text(loc.note or 'N/A')}`"
        )
        st.caption(
            f"Dedup Group: `{selected_rec.dedup_group_id or 'none'}` | "
            f"Reason Codes: `{', '.join(selected_rec.reason_codes) or 'none'}`"
        )

        url_str = selected_rec.canonical_url
        if url_str.startswith("https://") or url_str.startswith("http://"):
            trusted, _ = is_trusted_domain(
                url_str, trusted_domains=settings.trusted_primary_domains
            )
            st.link_button(
                "Open Source URL" if trusted else "Open External Source URL (Unverified Domain)",
                url_str,
            )
            st.code(url_str, language=None)
        else:
            st.code(f"Non-HTTP source reference: {url_str}", language=None)

        st.markdown("**Exact Sanitized Excerpt:**")
        st.text(sanitize_external_text(selected_rec.excerpt))

    # Structured Facts
    st.markdown("#### Structured Facts")
    default_sym = result.bundle.watchlist[0].symbol if result.bundle.watchlist else ""
    active_sym = st.session_state.get(KEY_SYMBOL, default_sym)
    show_all_facts = st.checkbox("Show facts for all symbols", value=False, key="facts_show_all")
    facts_to_show = [
        f
        for f in result.bundle.facts
        if show_all_facts or f.symbol is None or f.symbol == active_sym
    ]
    if facts_to_show:
        fact_rows = [
            {
                "fact_id": f.fact_id or "",
                "symbol": f.symbol or "MACRO",
                "period": f.period,
                "currency": f.currency,
                "units": f.units,
                "basis": f.basis.value,
                "metric": f.metric,
                "value": f.value if f.value is not None else "N/A (Unknown)",
                "evidence_id": f.evidence_id,
            }
            for f in facts_to_show
        ]
        st.dataframe(pd.DataFrame(fact_rows), use_container_width=True, hide_index=True)
    else:
        st.info("No structured facts available for the current filter (Live mode extracts excerpts without synthetic fact tables).")

    # Adversarial Debate & Judge Synthesis for active company
    symbols = [a.symbol for a in result.bundle.watchlist]
    debate_sym = st.selectbox(
        "Debate & Synthesis Company",
        options=symbols,
        index=symbols.index(active_sym) if active_sym in symbols else 0,
        key="debate_symbol_select",
    )

    debate_res = result.debates_by_symbol.get(debate_sym)
    briefs = (
        list(debate_res.briefs)
        if debate_res is not None
        else [b for b in result.bundle.briefs if b.symbol == debate_sym]
    )
    rebuttals = list(debate_res.rebuttals) if debate_res is not None else []
    synthesis = next(
        (s for s in reversed(result.bundle.syntheses) if s.symbol == debate_sym),
        debate_res.synthesis if debate_res is not None else None,
    )

    st.markdown(f"#### Adversarial Debate — {debate_sym}")
    for brief in briefs:
        with st.expander(f"{brief.agent_role.value.upper()} Brief ({len(brief.claims)} cited claim(s))", expanded=False):
            if brief.summary:
                st.write(sanitize_external_text(brief.summary))
            for claim in brief.claims:
                nums = ", ".join(str(x) for x in claim.numeric_values_cited) or "qualitative"
                st.write(f"- **[{claim.evidence_id}]** (cited values: `{nums}`): {sanitize_external_text(claim.claim_text)}")
            if brief.uncertainties:
                st.caption("Uncertainties: " + "; ".join(sanitize_external_text(u) for u in brief.uncertainties))
            st.caption(f"Invalidation condition: {sanitize_external_text(brief.invalidation_condition)}")

    with st.expander(f"Bounded Rebuttal Round ({len(rebuttals)} cross-examination notes)", expanded=False):
        if not rebuttals:
            st.info("No rebuttal round recorded (forecast abstained before debate).")
        for reb in rebuttals:
            st.write(
                f"- **{reb.agent_role.value.upper()} -> {reb.target_role.value.upper()}** "
                f"[{', '.join(reb.evidence_ids)}]: {sanitize_external_text(' '.join(reb.points))}"
            )

    if synthesis is not None:
        with st.container(border=True):
            st.markdown(f"#### Judge Synthesis — {debate_sym}")
            st.write(f"**Plain-Language Thesis:** {sanitize_external_text(synthesis.plain_language_thesis)}")
            st.write(f"**Strongest Bull:** {sanitize_external_text(synthesis.strongest_bull)}")
            st.write(f"**Strongest Bear:** {sanitize_external_text(synthesis.strongest_bear)}")
            st.warning(f"**Top Risk:** {sanitize_external_text(synthesis.top_risk)}")
            if synthesis.resolved_disagreements:
                st.write("**Resolved Disagreements:** " + "; ".join(sanitize_external_text(x) for x in synthesis.resolved_disagreements))
            if synthesis.open_uncertainties:
                st.write("**Open Uncertainties:** " + "; ".join(sanitize_external_text(x) for x in synthesis.open_uncertainties))
            if synthesis.change_triggers:
                st.write("**Change Triggers:** " + "; ".join(sanitize_external_text(x) for x in synthesis.change_triggers))
            st.caption(f"Cited evidence_ids: `{', '.join(synthesis.evidence_ids) or 'none'}`")


def _sector_slider_key(sector: str) -> str:
    if sector == "IT Services":
        return KEY_CUSTOM_IT_SHOCK
    if sector == "Financial Services":
        return KEY_CUSTOM_FIN_SHOCK
    slug = re.sub(r"[^a-z0-9]+", "_", sector.lower()).strip("_") or "sector"
    return f"custom_sector_shock_{slug}"


def _render_portfolio_tab(result: DeskPipelineResult, settings: DeskSettings) -> None:
    st.subheader("Long-Only INR Paper Portfolio & Stress Testing")
    st.info(DISCLAIMER_TEXT)
    st.caption(
        f"Risk Guardrails: Starting cash INR {settings.portfolio.starting_cash:,.0f} | "
        f"Max single position {settings.portfolio.max_position_weight:.0%} | "
        f"Max sector weight {settings.portfolio.max_sector_weight:.0%} | "
        f"Drawdown trigger {settings.portfolio.drawdown_trigger:.0%} -> "
        f"{settings.portfolio.drawdown_cash_floor:.0%} cash floor."
    )

    portfolio = result.bundle.portfolio
    if portfolio is None:
        st.info("Paper portfolio has not been simulated yet.")
        return

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Observed NAV", f"INR {portfolio.nav:,.2f}")
    m2.metric("High-Water Mark", f"INR {portfolio.high_water_mark:,.2f}")
    m3.metric("Realized Drawdown", f"{portfolio.drawdown * 100.0:.2f}%")
    m4.metric("Cash Balance", f"INR {portfolio.cash:,.2f}", delta=f"{portfolio.cash_weight * 100.0:.2f}% cash")
    m5.metric("Drawdown Brake", "TRIGGERED" if portfolio.drawdown_triggered else "Normal")

    if portfolio.stale_symbols or portfolio.valuation_notes:
        st.warning(
            "Quote Freshness / Valuation Notes: "
            + " | ".join(portfolio.valuation_notes or portfolio.stale_symbols)
        )

    st.markdown("#### Current Paper Holdings")
    if portfolio.holdings:
        holdings_df = pd.DataFrame(
            [
                {
                    "Symbol": h.symbol,
                    "Sector": h.sector,
                    "Shares": int(h.shares),
                    "Avg Cost (INR)": round(h.avg_cost, 2) if h.avg_cost is not None else None,
                    "Price (INR)": round(h.price, 2),
                    "Market Value (INR)": round(h.market_value, 2),
                    "Weight (%)": round(h.weight * 100.0, 2),
                    "Freshness": h.freshness_status.value,
                    "Quote Timestamp": _format_ts(h.price_timestamp),
                }
                for h in portfolio.holdings
            ]
        )
        st.dataframe(holdings_df, use_container_width=True, hide_index=True)
    else:
        st.info("Portfolio is currently 100% in INR cash (all forecasts abstained or below 50% threshold).")

    # Allocation Chart + Proposed vs Accepted Table + Rule Adjustments
    st.markdown("#### Allocation Chart & Proposed vs Accepted Weights")
    alloc_rows: list[dict[str, Any]] = []
    accepted_map = {h.symbol: h.weight for h in portfolio.holdings}
    sector_map = {a.symbol: a.sector for a in result.bundle.watchlist}
    for sym, prop_w in result.proposed_weights.items():
        acc_w = accepted_map.get(sym, 0.0)
        alloc_rows.append(
            {
                "Asset": sym,
                "Sector": sector_map.get(sym, "Equity"),
                "Proposed Weight (%)": round(prop_w * 100.0, 2),
                "Accepted Weight (%)": round(acc_w * 100.0, 2),
            }
        )
    alloc_rows.append(
        {
            "Asset": "INR Cash",
            "Sector": "Cash",
            "Proposed Weight (%)": round(max(0.0, 1.0 - sum(result.proposed_weights.values())) * 100.0, 2),
            "Accepted Weight (%)": round(portfolio.cash_weight * 100.0, 2),
        }
    )
    alloc_df = pd.DataFrame(alloc_rows)
    alloc_melt = alloc_df.melt(
        id_vars=["Asset", "Sector"],
        value_vars=["Proposed Weight (%)", "Accepted Weight (%)"],
        var_name="Stage",
        value_name="Weight (%)",
    )
    alloc_chart = (
        alt.Chart(alloc_melt)
        .mark_bar()
        .encode(
            x=alt.X("Asset:N"),
            y=alt.Y("Weight (%):Q"),
            color=alt.Color("Stage:N"),
            xOffset="Stage:N",
            tooltip=["Asset:N", "Sector:N", "Stage:N", alt.Tooltip("Weight (%):Q", format=".2f")],
        )
        .properties(height=250)
    )
    st.altair_chart(alloc_chart, use_container_width=True)
    st.dataframe(alloc_df, use_container_width=True, hide_index=True)

    st.markdown("#### Risk Rule Adjustments (Audit Log)")
    if portfolio.rule_adjustments:
        adj_df = pd.DataFrame(
            [
                {
                    "Symbol": adj.symbol,
                    "Rule": adj.rule_name,
                    "Proposed (%)": round(adj.proposed_weight * 100.0, 2),
                    "Accepted (%)": round(adj.accepted_weight * 100.0, 2),
                    "Reason": adj.reason,
                }
                for adj in portfolio.rule_adjustments
            ]
        )
        st.dataframe(adj_df, use_container_width=True, hide_index=True)
    else:
        st.caption("No proposed weights breached position, sector, freshness, or drawdown caps.")

    # Interactive Stress Test Section (strictly separate from observed NAV/drawdown)
    st.divider()
    st.markdown("#### Interactive Stress Test (Hypothetical — Strictly Separate from Observed NAV/Drawdown)")
    st.warning(
        "Hypothetical stress scenarios below do NOT mutate or overwrite observed paper portfolio NAV "
        f"(INR {portfolio.nav:,.2f}) or realized drawdown ({portfolio.drawdown * 100.0:.2f}%)."
    )

    if result.bundle.stress_tests:
        suite_rows = [
            {
                "Scenario": sr.scenario_name,
                "Starting NAV (INR)": round(sr.starting_nav, 2),
                "Stressed NAV (INR)": round(sr.stressed_nav, 2),
                "Scenario Return (%)": round(sr.scenario_return_pct, 2),
                "Post-Stress Drawdown (%)": round((sr.post_stress_drawdown or 0.0) * 100.0, 2),
                "Triggers Hit": ", ".join(sr.triggers_hit) if sr.triggers_hit else "None",
                "Per-Holding P&L (INR)": ", ".join(
                    f"{sym}: {val:+,.2f}" for sym, val in sr.holding_contributions.items()
                )
                or "No equity holdings",
            }
            for sr in result.bundle.stress_tests
        ]
        st.dataframe(pd.DataFrame(suite_rows), use_container_width=True, hide_index=True)

    with st.container(border=True):
        st.markdown("**Custom Sector Shock Simulator**")
        active_sectors = list(dict.fromkeys(a.sector for a in result.bundle.watchlist))
        if not active_sectors:
            active_sectors = list(dict.fromkeys(h.sector for h in portfolio.holdings))
        slider_cols = st.columns(max(1, len(active_sectors)))
        sector_inputs: dict[str, int] = {}
        for idx, sector in enumerate(active_sectors):
            s_key = _sector_slider_key(sector)
            default_pct = -12 if "financ" in sector.lower() or "bank" in sector.lower() else -15
            with slider_cols[idx]:
                sector_inputs[sector] = st.slider(
                    f"{sector} Shock (%)",
                    min_value=-50,
                    max_value=20,
                    value=int(st.session_state.get(s_key, default_pct)),
                    step=1,
                    key=s_key,
                )

        if st.button("Run Custom Stress Test", key="run_custom_stress_btn"):
            label_parts = [f"{sec} {pct:+d}%" for sec, pct in sector_inputs.items()]
            custom_shock = StressShock(
                scenario_name=f"Custom ({', '.join(label_parts)})",
                sector_shocks={sec: pct / 100.0 for sec, pct in sector_inputs.items()},
            )
            st.session_state[KEY_CUSTOM_STRESS_RESULT] = run_stress_test(
                portfolio, custom_shock, settings.portfolio
            )

        custom_res = st.session_state.get(KEY_CUSTOM_STRESS_RESULT)
        if custom_res is not None:
            cm1, cm2, cm3, cm4 = st.columns(4)
            cm1.metric("Starting NAV", f"INR {custom_res.starting_nav:,.2f}")
            cm2.metric("Stressed NAV", f"INR {custom_res.stressed_nav:,.2f}")
            cm3.metric("Scenario Return", f"{custom_res.scenario_return_pct:+.2f}%")
            cm4.metric(
                "Post-Stress Drawdown",
                f"{(custom_res.post_stress_drawdown or 0.0) * 100.0:.2f}%",
            )
            st.caption(
                "Post-stress triggers hit: "
                + (", ".join(custom_res.triggers_hit) if custom_res.triggers_hit else "None")
            )
            breakdown = compute_holding_stress_breakdown(portfolio, custom_res)
            if breakdown:
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Symbol": sym,
                                "INR Impact": vals["inr_impact"],
                                "% of Starting NAV": vals["pct_of_nav"],
                                "Holding Return (%)": vals["holding_return_pct"],
                            }
                            for sym, vals in breakdown.items()
                        ]
                    ),
                    use_container_width=True,
                    hide_index=True,
                )


def _render_shock_decision_panel(step: ShockStepRecord) -> None:
    comp = step.comparison
    cand = step.candidate_record
    badge_label, badge_color = _shock_badge(comp.classification)

    with st.container(border=True):
        st.markdown("#### Market Shock Decision Panel")
        h1, h2, h3 = st.columns([2, 2, 2])
        with h1:
            st.badge(badge_label, color=badge_color)
        with h2:
            st.caption(f"Target Symbol: `{step.target_symbol}` | Shock ID: `{comp.shock_item_id}`")
        with h3:
            st.caption(f"Frozen Snapshot ID: `{comp.frozen_snapshot_id}`")

        if comp.unchanged_enforced:
            st.success(
                "Deterministic Unchanged Guarantee Enforced: Pending, quarantined, and duplicate items "
                "NEVER alter forecasts, theses, or paper portfolio weights."
            )

        st.write(f"**Decision Reason:** {sanitize_external_text(comp.reason)}")
        if cand is not None and cand.reason_codes:
            st.caption(f"Reason Codes: `{', '.join(cand.reason_codes)}`")
        st.caption(
            f"Evidence Used: `{', '.join(comp.evidence_used) if comp.evidence_used else 'None (rejected/collapsed)'}`"
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "Before Probability",
            f"{comp.before_prob * 100.0:.2f}%" if comp.before_prob is not None else "ABSTAINED",
        )
        m2.metric(
            "After Probability",
            f"{comp.after_prob * 100.0:.2f}%" if comp.after_prob is not None else "ABSTAINED",
        )
        m3.metric(
            "Forecast Change (pp)",
            f"{comp.delta_pp:+.2f} pp" if comp.delta_pp is not None else "N/A",
        )
        m4.metric("Portfolio NAV", f"INR {step.after_portfolio_nav:,.2f}")

        st.write(f"**Portfolio Impact:** {sanitize_external_text(comp.portfolio_impact_summary)}")

        t_col1, t_col2 = st.columns(2)
        with t_col1:
            st.markdown("**Before Thesis**")
            st.text(sanitize_external_text(comp.before_thesis))
        with t_col2:
            st.markdown("**After Thesis**")
            st.text(sanitize_external_text(comp.after_thesis))

        weight_rows = [
            {
                "Symbol": sym,
                "Before Weight (%)": round(step.before_weights.get(sym, 0.0) * 100.0, 2),
                "After Weight (%)": round(step.after_weights.get(sym, 0.0) * 100.0, 2),
                "Delta (pp)": round(
                    (step.after_weights.get(sym, 0.0) - step.before_weights.get(sym, 0.0)) * 100.0,
                    2,
                ),
            }
            for sym in sorted(set(step.before_weights) | set(step.after_weights))
        ]
        if weight_rows:
            st.dataframe(pd.DataFrame(weight_rows), use_container_width=True, hide_index=True)


def _render_market_shock_tab(result: DeskPipelineResult, settings: DeskSettings) -> None:
    max_chars = settings.max_shock_input_chars
    max_shocks = settings.max_shocks_per_session
    st.subheader("Market Shock Trust Gate & Frozen-Snapshot Simulator")
    st.caption(
        f"Submit breaking news, official releases, or arbitrary user claims (max {max_chars} chars; "
        f"{len(result.shock_steps)}/{max_shocks} session submissions used). "
        "All submissions are isolated to your current browser session."
    )

    presets: list[MarketShockPreset] = []
    try:
        presets = load_market_shock_presets(settings)
    except Exception:  # noqa: BLE001
        presets = []

    if presets:
        st.markdown("**Quick-Load Demo Presets**")
        cols = st.columns(len(presets))
        for idx, preset in enumerate(presets):
            with cols[idx]:
                tag = " [Synthetic]" if preset.is_synthetic else ""
                st.button(
                    f"{preset.label}{tag}",
                    key=f"preset_btn_{preset.preset_id}",
                    on_click=load_preset_into_form,
                    args=(preset,),
                    help=preset.description,
                    use_container_width=True,
                )

    tracked_symbols = [a.symbol for a in result.bundle.watchlist]
    symbol_options = ["(Auto / Active Symbol)", *tracked_symbols]
    current_sym_choice = st.session_state.get(KEY_SHOCK_SYMBOL, "(Auto / Active Symbol)")
    if current_sym_choice not in symbol_options:
        current_sym_choice = "(Auto / Active Symbol)"

    headline_val = st.text_area(
        "Headline or Filing / News Text (arbitrary custom text supported)",
        key=KEY_SHOCK_HEADLINE,
        max_chars=max_chars,
        height=120,
        placeholder="Paste an RBI/NSE release, rumor, prompt-injection test, or duplicate headline...",
    )
    c_url, c_sym = st.columns([2, 1])
    with c_url:
        url_val = st.text_input(
            "Source URL (optional — allowlisted primary domains verified)",
            key=KEY_SHOCK_URL,
            placeholder="https://www.rbi.org.in/...",
        )
    with c_sym:
        sym_val = st.selectbox(
            "Symbol (optional)",
            options=symbol_options,
            index=symbol_options.index(current_sym_choice),
            key=KEY_SHOCK_SYMBOL,
        )

    st.caption(f"Character count: {len(headline_val)} / {max_chars}")
    if st.button("Submit Market Shock", type="primary", key="submit_market_shock_btn"):
        submit_shock_into_session(
            headline_or_text=headline_val,
            source_url=url_val,
            symbol_choice=sym_val,
            settings=settings,
        )
        st.rerun()

    shock_err = st.session_state.get(KEY_LAST_SHOCK_ERROR)
    if shock_err:
        st.error(sanitize_external_text(str(shock_err)))

    if result.shock_steps:
        _render_shock_decision_panel(result.shock_steps[-1])

        if len(result.shock_steps) > 1:
            st.markdown("#### Session Market Shock History")
            hist_rows = [
                {
                    "Submitted (UTC)": _format_ts(step.submitted_at),
                    "Symbol": step.target_symbol,
                    "Classification": step.comparison.classification.value,
                    "Delta (pp)": step.comparison.delta_pp,
                    "Snapshot ID": step.comparison.frozen_snapshot_id,
                    "Unchanged Enforced": step.comparison.unchanged_enforced,
                    "Shock ID": step.comparison.shock_item_id,
                }
                for step in reversed(result.shock_steps)
            ]
            st.dataframe(pd.DataFrame(hist_rows), use_container_width=True, hide_index=True)
    else:
        st.info(
            "No Market Shock submitted in this session yet. Load one of the 4 presets above or enter "
            "custom text to test verification gating on the frozen snapshot."
        )


def render_dashboard(settings: Optional[DeskSettings] = None) -> None:
    """Render the complete Signal in the Noise Streamlit dashboard."""
    cfg = settings or get_settings()
    st.title("Signal in the Noise — AI Equity Research Desk")
    st.info(DISCLAIMER_TEXT)

    result = ensure_session_initialized(settings=cfg)
    _render_sidebar(cfg, result)

    last_error = st.session_state.get(KEY_LAST_ERROR)
    if last_error:
        st.error(sanitize_external_text(str(last_error)))

    if result is None:
        st.warning("No analysis data loaded. Choose Fixture (Offline) or Replay in the sidebar and click Run Analysis.")
        return

    tab_research, tab_evidence, tab_portfolio, tab_shock = st.tabs(
        ["Research", "Evidence & Debate", "Paper Portfolio", "Market Shock"]
    )
    with tab_research:
        _render_research_tab(result, cfg)
    with tab_evidence:
        _render_evidence_and_debate_tab(result, cfg)
    with tab_portfolio:
        _render_portfolio_tab(result, cfg)
    with tab_shock:
        _render_market_shock_tab(result, cfg)
