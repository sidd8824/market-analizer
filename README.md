# Signal Desk — Citation-Grounded Indian Equity Research & Risk Sandbox

[![CI](https://github.com/sidd8824/market-analizer/actions/workflows/ci.yml/badge.svg)](https://github.com/sidd8824/market-analizer/actions/workflows/ci.yml)

A Python research desk and deterministic INR paper-portfolio simulator that forces every directional equity claim through a **trust gate**, **multi-agent adversarial debate** (`Bull`, `Bear`, `Skeptic`, `Judge`), **citation & number validation**, and **hard portfolio risk caps** before producing plain-language English or Hindi summaries.

> **Educational & Paper-Simulation Only:** No brokerage connection, no real-money execution, no SEBI-registered investment advice, and no promised returns. Synthetic shock fixtures are explicitly tagged `is_synthetic=true`.

---

## Quickstart (30 Seconds, Offline-Safe)

Requires **Python 3.11+** (tested on `3.12` in CI and `3.15.2` locally on macOS arm64).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt -e .

# 1. Run all 50 unit & integration tests
pytest -v

# 2. Run headless CLI analysis (no browser/UI or API keys needed)
python -m signal_desk --mode fixture

# 3. Optional: launch the 4-tab Streamlit UI
streamlit run app.py
```

Example output from `python -m signal_desk --mode fixture`:

```json
{
  "analysis_id": "analysis-fixture-20261210T102032Z",
  "mode": "fixture",
  "snapshot_id": "snap-fixture-20261210-126d",
  "benchmark": "^NSEI",
  "horizon_sessions": 20,
  "forecasts": [
    {"symbol": "TCS", "probability": 0.6767, "abstained": false, "baseline_probability": 0.55667},
    {"symbol": "INFY", "probability": 0.6288, "abstained": false, "baseline_probability": 0.533848},
    {"symbol": "HDFCBANK", "probability": 0.445, "abstained": false, "baseline_probability": 0.549986}
  ],
  "portfolio_nav": 1000000.0,
  "portfolio_currency": "INR",
  "warnings": []
}
```

---

## Architecture

```mermaid
flowchart LR
    A["Adapters (prices, filings, macro, news)\nstrict fixture / replay / live isolation"] --> B["Trust Gate & Dedup\nallowlist, injection scan, sanitization"]
    B --> C["Parallel Debate + Rebuttal + Judge\nBull, Bear, Skeptic -> JudgeSynthesis"]
    C --> D["Citation & Numeric Validator\nfail-closed on bad IDs or numbers"]
    D --> E["Forecast Contract & Purged Walk-Forward Eval\nzero-leakage baseline + Brier score"]
    E --> F["INR Paper Portfolio & Stress Suite\n25% pos / 40% sector / 10% DD -> 50% cash"]
    F --> G["CLI JSON/CSV & Optional Streamlit UI\nEN / HI explanations"]
```

- **Trust Gate & Market Shock Defense ([verifier.py](src/signal_desk/ingestion/verifier.py), [shock.py](src/signal_desk/forecast/shock.py))**: Partitions inputs into `verified`, `pending_verification`, or `quarantined`; collapses syndicated duplicates (`dedup_group_id`); enforces HTTPS redirect-safe allowlisting; and freezes the price `snapshot_id` during shock comparisons so unverified rumors, prompt injections, and duplicates leave probabilities, theses, and portfolio weights **deterministically unchanged**.
- **Strict Citation Validation ([citation_validator.py](src/signal_desk/ingestion/citation_validator.py))**: Rejects nonexistent/unverified `evidence_id`s, rejects numeric mismatches (including sign flips like `+12%` vs `-12%`), and re-validates all fields of the final `JudgeSynthesis`. Abstains cleanly (`probability=None`) when evidence or price history is insufficient.
- **Deterministic Risk Engine ([simulator.py](src/signal_desk/portfolio/simulator.py), [stress.py](src/signal_desk/portfolio/stress.py))**: Long-only `1,000,000 INR` paper simulator enforcing whole-share rounding, `25%` max single-position weight, `40%` max sector weight, `10%` drawdown trigger (enforcing a `50%` cash floor), stale/missing quote guards, and non-mutating sector/symbol stress scenarios generated dynamically from active watchlist sectors.

---

## Honest Results & Known Limitations

We prefer surfacing real weaknesses plainly rather than spinning metrics:

1. **No Demonstrated Forecasting Edge (Yet)**: Across the 126-session offline snapshot (`2026-06-10` to `2026-12-10`, `4` non-overlapping 20-session windows per stock = **`12` resolved windows total**), the zero-leakage trailing baseline scores **`0.290329` Brier**—which is **worse than a constant 50% coin-flip (`0.250000`)** and only edges out the expanding base-rate reference (`0.305971`). A 12-window sample is too small for statistical significance, and no predictive alpha is claimed; the baseline serves purely as an honest, non-leaking benchmark.
2. **Keyless Default Mode Uses Deterministic Reasoning**: In `fixture` (default) and `replay` modes—or in `live` mode without keys—`DeskLLMClient` runs a deterministic evidence-scoring fallback (`provider="local"`, `model_name="deterministic-fallback"`) so public demos cannot drain API quotas and never pretend an LLM ran live. Set `OPENAI_API_KEY` or `GEMINI_API_KEY` with `SIGNAL_DESK_MODE=live` for live structured LLM debate calls.
3. **Public Indian Market Data Constraints**: Live price fetching uses Yahoo Finance (`query1.finance.yahoo.com` / `yfinance`), which is unofficial and restricted to **personal, educational, and research use only**. NSE corporate announcements (`nseindia.in` / `nsearchives.nseindia.in`) require session cookies, while `nseindia.in/api/quote-equity` and `api.bseindia.com` return HTTP `403`. On macOS Python `3.15` builds missing system CA certs, adapters use `httpx`/`certifi` instead of stdlib `urllib.request`.

---

## Configuration (Zero Hardcoded Watchlist/Limits)

Copy `.env.example` to `.env` to override defaults without touching code:

| Env Variable | Purpose | Default |
| :--- | :--- | :--- |
| `SIGNAL_DESK_MODE` | `fixture`, `replay`, or `live` | `fixture` |
| `SIGNAL_DESK_WATCHLIST_JSON` | JSON file path or payload for custom equities & benchmark | `TCS`, `INFY`, `HDFCBANK` vs `^NSEI` |
| `SIGNAL_DESK_PORTFOLIO_JSON` | JSON file path or payload for `PortfolioConfig` caps | `1M INR`, `25%` pos, `40%` sector, `10%` DD |
| `SIGNAL_DESK_HORIZON_SESSIONS` | Forecast horizon in trading sessions | `20` |
| `SIGNAL_DESK_TRUSTED_DOMAINS` | Comma-separated HTTPS allowlist for primary disclosures | RBI, NSE, BSE, SEBI, SEC EDGAR, IR |
| `SIGNAL_DESK_LIVE_RBI_URLS` | Comma-separated RBI release URLs fetched in `live` mode | RBI MPC `prid=64116` |
| `OPENAI_API_KEY` / `GEMINI_API_KEY` | Optional server-side LLM credentials (OpenAI-compat or Gemini) | Unset (deterministic fallback) |

See [`.env.example`](.env.example) for all 15+ runtime bounds (`SIGNAL_DESK_STALE_AFTER_HOURS`, `SIGNAL_DESK_LLM_MAX_CALLS`, `SIGNAL_DESK_SECTOR_MACRO_TILTS_JSON`, etc.).

---

## Deployment & Extended Docs

- **Streamlit Community Cloud**: Deploy `app.py` with `requirements.txt`; keep `SIGNAL_DESK_MODE = "fixture"` in Secrets for unauthenticated public demos.
- **Detailed Technical Reference, Source Register & Rubric Matrix**: [docs/RUBRIC_MAPPING.md](docs/RUBRIC_MAPPING.md) (includes AI-assisted engineering disclosure).
- **2-Minute Demo Script**: [docs/demo_outline.md](docs/demo_outline.md)
- **Submission Checklist**: [docs/SUBMISSION_CHECKLIST.md](docs/SUBMISSION_CHECKLIST.md)
