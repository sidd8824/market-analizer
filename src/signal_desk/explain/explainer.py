"""Beginner-friendly plain-language and Hindi explainer for verified desk outputs."""

from __future__ import annotations

from typing import Literal, Optional

from signal_desk.models import (
    AssetSpec,
    ForecastRecord,
    JudgeSynthesis,
    PortfolioConfig,
    PortfolioState,
    StressTestResult,
)


def _dedup_ids(forecast: ForecastRecord, synthesis: JudgeSynthesis) -> list[str]:
    seen: list[str] = []
    for ev_id in [*forecast.evidence_ids, *synthesis.evidence_ids]:
        if ev_id and ev_id not in seen:
            seen.append(ev_id)
    return seen


def _fmt_pct(ratio: float) -> str:
    return f"{ratio * 100.0:.2f}%"


def _fmt_money(amount: float, currency: str = "INR") -> str:
    return f"{currency} {amount:,.2f}"


def _fmt_prob(prob: float) -> str:
    return f"{prob * 100.0:.1f}% ({prob:.2f})"


def _format_stress_lines(
    symbol: str,
    stress_results: list[StressTestResult] | None,
    language: Literal["en", "hi"],
    currency: str = "INR",
) -> str:
    if not stress_results:
        return ""

    lines: list[str] = []
    for res in stress_results:
        impact = res.holding_contributions.get(symbol)
        dd_str = _fmt_pct(res.post_stress_drawdown) if res.post_stress_drawdown is not None else "N/A"
        triggers = ", ".join(res.triggers_hit) if res.triggers_hit else "none"
        if language == "hi":
            impact_text = (
                f"{symbol} असर: {_fmt_money(impact, currency)}"
                if impact is not None
                else f"{symbol} असर: {currency} 0.00"
            )
            lines.append(
                f"- {res.scenario_name}: पोर्टफोलियो बदलाव {res.scenario_return_pct:+.2f}%, "
                f"तनाव के बाद मूल्य {_fmt_money(res.stressed_nav, currency)}, "
                f"अनुमानित गिरावट {dd_str}, {impact_text}, नियम अलर्ट: {triggers}."
            )
        else:
            impact_text = (
                f"{symbol} impact: {_fmt_money(impact, currency)}"
                if impact is not None
                else f"{symbol} impact: {currency} 0.00"
            )
            lines.append(
                f"- {res.scenario_name}: portfolio return {res.scenario_return_pct:+.2f}%, "
                f"stressed value {_fmt_money(res.stressed_nav, currency)}, "
                f"post-stress drawdown {dd_str}, {impact_text}, triggers: {triggers}."
            )
    return "\n".join(lines)


def _format_portfolio_section(
    asset: AssetSpec,
    forecast: ForecastRecord,
    portfolio: PortfolioState | None,
    language: Literal["en", "hi"],
    portfolio_config: Optional[PortfolioConfig] = None,
) -> str:
    cfg = portfolio_config or PortfolioConfig()
    currency = cfg.currency
    if portfolio is None:
        if language == "hi":
            return (
                f"अभी {asset.symbol} के लिए कोई सक्रिय पेपर पोर्टफोलियो स्थिति नहीं जुड़ी है। "
                f"मानक सुरक्षा नियम: किसी एक शेयर में अधिकतम {_fmt_pct(cfg.max_position_weight)} निवेश, "
                f"एक सेक्टर में अधिकतम {_fmt_pct(cfg.max_sector_weight)} निवेश, और कुल गिरावट "
                f"{_fmt_pct(cfg.drawdown_trigger)} होने पर कम से कम {_fmt_pct(cfg.drawdown_cash_floor)} "
                f"नकद ({currency}) सुरक्षित रखा जाता है।"
            )
        return (
            f"No paper portfolio snapshot is attached yet for {asset.symbol}. "
            f"Standard safety rules cap any single stock at {_fmt_pct(cfg.max_position_weight)}, "
            f"cap any single sector at {_fmt_pct(cfg.max_sector_weight)}, and require at least "
            f"{_fmt_pct(cfg.drawdown_cash_floor)} cash ({currency}) if portfolio drawdown reaches "
            f"{_fmt_pct(cfg.drawdown_trigger)}."
        )

    holding = next((h for h in portfolio.holdings if h.symbol == asset.symbol), None)
    adjustments = [adj for adj in portfolio.rule_adjustments if adj.symbol == asset.symbol]
    is_stale = asset.symbol in portfolio.stale_symbols

    if language == "hi":
        parts: list[str] = []
        if holding is not None:
            parts.append(
                f"पेपर पोर्टफोलियो में {asset.symbol} ({asset.sector}) के {holding.shares:g} शेयर "
                f"{_fmt_money(holding.price, currency)} प्रति शेयर पर हैं, कुल मूल्य {_fmt_money(holding.market_value, currency)} "
                f"(हिस्सा {_fmt_pct(holding.weight)})।"
            )
        else:
            reason_note = (
                "अनिश्चित पूर्वानुमान के कारण नया निवेश रोका गया"
                if forecast.abstained
                else "वर्तमान में इस शेयर में कोई हिस्सेदारी नहीं है"
            )
            parts.append(f"पेपर पोर्टफोलियो में {asset.symbol} की हिस्सेदारी 0.00% है ({reason_note})।")

        parts.append(
            f"कुल पोर्टफोलियो मूल्य {_fmt_money(portfolio.nav, currency)}, नकद {_fmt_money(portfolio.cash, currency)} "
            f"({_fmt_pct(portfolio.cash_weight)}), वर्तमान गिरावट {_fmt_pct(portfolio.drawdown)}।"
        )
        if portfolio.drawdown_triggered:
            parts.append(
                "सुरक्षा नियम सक्रिय (drawdown_triggered=True): गिरावट सीमा पार होने के कारण नई इक्विटी खरीद रोकी गई है।"
            )
        if is_stale:
            parts.append(
                f"बाज़ार भाव चेतावनी: {asset.symbol} का भाव पुराना/अनुपलब्ध (stale) है, इसलिए हिस्सेदारी बढ़ाना रोका गया है।"
            )
        for adj in adjustments:
            parts.append(
                f"नियम समायोजन [{adj.rule_name}]: प्रस्तावित {_fmt_pct(adj.proposed_weight)} से "
                f"स्वीकृत {_fmt_pct(adj.accepted_weight)} किया गया ({adj.reason})।"
            )
        return " ".join(parts)

    parts = []
    if holding is not None:
        parts.append(
            f"In the paper portfolio, {asset.symbol} ({asset.sector}) holds {holding.shares:g} shares "
            f"at {_fmt_money(holding.price, currency)} each, worth {_fmt_money(holding.market_value, currency)} "
            f"({_fmt_pct(holding.weight)} of the portfolio)."
        )
    else:
        reason_note = (
            "no new allocation because the forecast abstained"
            if forecast.abstained
            else "no current position held"
        )
        parts.append(f"The paper portfolio currently holds 0.00% in {asset.symbol} ({reason_note}).")

    parts.append(
        f"Total portfolio value is {_fmt_money(portfolio.nav, currency)}, with {_fmt_money(portfolio.cash, currency)} "
        f"({_fmt_pct(portfolio.cash_weight)}) held safely in cash and current drawdown at "
        f"{_fmt_pct(portfolio.drawdown)}."
    )
    if portfolio.drawdown_triggered:
        parts.append(
            "Safety brake active (drawdown_triggered=True): additional equity buying is blocked "
            "to protect capital."
        )
    if is_stale:
        parts.append(
            f"Quote freshness alert: {asset.symbol} price is marked stale/missing, so increasing "
            "exposure is blocked."
        )
    for adj in adjustments:
        parts.append(
            f"Rule adjustment [{adj.rule_name}]: adjusted weight from {_fmt_pct(adj.proposed_weight)} "
            f"to {_fmt_pct(adj.accepted_weight)} ({adj.reason})."
        )
    return " ".join(parts)


def build_beginner_explanation(
    asset: AssetSpec,
    synthesis: JudgeSynthesis,
    forecast: ForecastRecord,
    portfolio: PortfolioState | None = None,
    stress_results: list[StressTestResult] | None = None,
    language: Literal["en", "hi"] = "en",
    *,
    portfolio_config: Optional[PortfolioConfig] = None,
) -> dict[str, str]:
    """Build structured, jargon-free beginner explanation sections in English or Hindi.

    All numerical values and ``evidence_id`` identifiers are preserved verbatim
    across both languages.
    """
    if language not in ("en", "hi"):
        raise ValueError(f"Unsupported language {language!r}; expected 'en' or 'hi'.")

    cfg = portfolio_config or PortfolioConfig()
    currency = cfg.currency
    evidence_ids = _dedup_ids(forecast, synthesis)
    end_session_text = str(forecast.end_session) if forecast.end_session else f"T+{forecast.horizon_sessions}"
    stress_block = _format_stress_lines(asset.symbol, stress_results, language, currency=currency)
    portfolio_section = _format_portfolio_section(
        asset, forecast, portfolio, language, portfolio_config=cfg
    )

    if language == "hi":
        prob_badge = (
            "रोका गया (Abstained)"
            if forecast.abstained or forecast.probability is None
            else f"{_fmt_prob(forecast.probability)} बेहतर प्रदर्शन संभावना"
        )
        headline = (
            f"{asset.name} ({asset.symbol}, {asset.sector}) — "
            f"{forecast.horizon_sessions}-सत्र दृष्टिकोण: {prob_badge}"
        )

        resolved_note_hi = (
            f" सुलझे हुए तथ्य: {'; '.join(synthesis.resolved_disagreements)}"
            if synthesis.resolved_disagreements
            else ""
        )
        thesis_plain = (
            f"सरल भाषा में मुख्य विचार: यह विश्लेषण पूछता है कि क्या {asset.symbol} अगले "
            f"{forecast.horizon_sessions} ट्रेडिंग सत्रों ({forecast.start_session} से "
            f"{end_session_text}) में {forecast.benchmark} सूचकांक से अधिक रिटर्न देगा। "
            f"निष्कर्ष: {synthesis.plain_language_thesis} "
            f"सकारात्मक पक्ष (Bull): {synthesis.strongest_bull} "
            f"सावधानी पक्ष (Bear): {synthesis.strongest_bear}{resolved_note_hi}"
        )

        if forecast.abstained or forecast.probability is None:
            why_prob = (
                f"अनुमान क्यों रोका गया (Abstained): पर्याप्त या ताज़ा प्रमाण न होने के कारण "
                f"सिस्टम ने कोई अनुमानित प्रतिशत नहीं दिया (reason: {forecast.abstention_reason})। "
                "अधूरे डेटा पर अंदाज़ा लगाने के बजाय रुकना शुरुआती निवेशकों की सुरक्षा के लिए है।"
            )
        else:
            baseline_note = (
                f" ऐतिहासिक आधार-दर (baseline) {_fmt_prob(forecast.baseline_probability)} है।"
                if forecast.baseline_probability is not None
                else ""
            )
            why_prob = (
                f"यह संभावना {_fmt_prob(forecast.probability)} क्यों है: अगले "
                f"{forecast.horizon_sessions} सत्रों में {asset.symbol} के {forecast.benchmark} "
                f"से आगे निकलने की अनुमानित संभावना {_fmt_prob(forecast.probability)} आंकी गई है।"
                f"{baseline_note} आधार तर्क: {forecast.rationale} "
                "ध्यान रखें: यह एक सांख्यिकीय संभावना है, किसी लाभ की गारंटी नहीं।"
            )

        triggers_text = (
            "; ".join(synthesis.change_triggers)
            if synthesis.change_triggers
            else "नए तिमाही नतीजे या नियामक अपडेट"
        )
        top_risk_parts = [
            f"प्रमुख जोखिम: {synthesis.top_risk}",
            f"विचार बदलने के संकेत (Change triggers): {triggers_text}.",
        ]
        if stress_block:
            top_risk_parts.append(f"तनाव परीक्षण (Stress Test — वास्तविक NAV से अलग):\n{stress_block}")
        top_risk_plain = " ".join(top_risk_parts)

        uncertainties = (
            "; ".join(synthesis.open_uncertainties)
            if synthesis.open_uncertainties
            else "बाज़ार की अल्पकालिक अस्थिरता"
        )
        uncertainty_and_disclaimer = (
            f"खुली अनिश्चितताएँ: {uncertainties}। "
            f"अस्वीकरण (Disclaimer): यह आउटपुट केवल शैक्षिक पेपर-पोर्टफोलियो सिमुलेशन ({currency}) है। "
            "यह निवेश सलाह नहीं है (SEBI-पंजीकृत सिफारिश या शेयर खरीदने/बेचने की सलाह नहीं)।"
        )

        citations_str = ", ".join(evidence_ids) if evidence_ids else "none"
        citation_footer = (
            f"सत्यापित प्रमाण IDs (evidence_ids): [{citations_str}] | "
            f"forecast_id: {forecast.forecast_id} (v{forecast.version}) | "
            f"snapshot_id: {forecast.snapshot_id} | mode: {forecast.mode.value}"
        )
    else:
        prob_badge = (
            "Abstained (No Prediction)"
            if forecast.abstained or forecast.probability is None
            else f"{_fmt_prob(forecast.probability)} chance to beat {forecast.benchmark}"
        )
        headline = (
            f"{asset.name} ({asset.symbol}, {asset.sector}) — "
            f"{forecast.horizon_sessions}-Session Outlook: {prob_badge}"
        )

        resolved_note_en = (
            f" Verified details: {'; '.join(synthesis.resolved_disagreements)}"
            if synthesis.resolved_disagreements
            else ""
        )
        thesis_plain = (
            f"Plain-language thesis: This check asks whether {asset.symbol} will deliver a higher "
            f"return than {forecast.benchmark} over the next {forecast.horizon_sessions} trading "
            f"sessions ({forecast.start_session} to {end_session_text}). "
            f"Summary: {synthesis.plain_language_thesis} "
            f"Positive case: {synthesis.strongest_bull} "
            f"Caution case: {synthesis.strongest_bear}{resolved_note_en}"
        )

        if forecast.abstained or forecast.probability is None:
            why_prob = (
                f"Why the desk abstained: No probability was issued because verified evidence was "
                f"insufficient or stale ({forecast.abstention_reason}). Abstaining protects "
                "first-time investors from guessing when key facts are missing."
            )
        else:
            baseline_note = (
                f" The historical base-rate reference is {_fmt_prob(forecast.baseline_probability)}."
                if forecast.baseline_probability is not None
                else ""
            )
            why_prob = (
                f"Why the probability is {_fmt_prob(forecast.probability)}: Based on verified "
                f"evidence, {asset.symbol} is estimated to have a {_fmt_prob(forecast.probability)} "
                f"chance of beating {forecast.benchmark} over {forecast.horizon_sessions} trading "
                f"sessions.{baseline_note} Rationale: {forecast.rationale} "
                "Remember: a probability reflects odds, not a guarantee."
            )

        triggers_text = (
            "; ".join(synthesis.change_triggers)
            if synthesis.change_triggers
            else "upcoming quarterly results or policy changes"
        )
        top_risk_parts = [
            f"Top risk to watch: {synthesis.top_risk}",
            f"What could change this view: {triggers_text}.",
        ]
        if stress_block:
            top_risk_parts.append(
                f"Hypothetical stress tests (kept separate from realized NAV):\n{stress_block}"
            )
        top_risk_plain = " ".join(top_risk_parts)

        uncertainties = (
            "; ".join(synthesis.open_uncertainties)
            if synthesis.open_uncertainties
            else "short-term market volatility"
        )
        uncertainty_and_disclaimer = (
            f"Open uncertainties: {uncertainties}. "
            f"Disclaimer: This summary is an educational paper-portfolio simulation in {currency} and is "
            "NOT SEBI-registered investment advice or a recommendation to buy or sell securities."
        )

        citations_str = ", ".join(evidence_ids) if evidence_ids else "none"
        citation_footer = (
            f"Verified evidence_ids: [{citations_str}] | "
            f"forecast_id: {forecast.forecast_id} (v{forecast.version}) | "
            f"snapshot_id: {forecast.snapshot_id} | mode: {forecast.mode.value}"
        )

    return {
        "headline": headline,
        "thesis_plain": thesis_plain,
        "why_prob_is_what_it_is": why_prob,
        "top_risk_plain": top_risk_plain,
        "portfolio_rule_plain": portfolio_section,
        "uncertainty_and_disclaimer": uncertainty_and_disclaimer,
        "citation_footer": citation_footer,
    }
