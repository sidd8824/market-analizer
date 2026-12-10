# Signal in the Noise — AI Equity Research Desk

An educational, citation-grounded AI equity research desk and deterministic INR paper-portfolio simulator built for first-time Indian retail investors. The desk covers **TCS** and **INFY** (`IT Services`) alongside **HDFCBANK** (`Financial Services`), benchmarked against **NIFTY 50** (`^NSEI`) over a falsifiable 20-trading-session horizon.

> **Educational & Simulation Disclaimer:**
> This project is strictly for **educational research and INR paper-portfolio simulation only**. It provides **no brokerage integration, no real-money trading, no SEBI-registered investment advice, no buy/sell recommendations, and no promised or guaranteed returns**. All market shock presets marked `[Synthetic]` are clearly labeled test fixtures used solely to demonstrate manipulation resistance.

---

## 1. Local Start Commands

The project targets Python `>=3.11` (verified locally on macOS arm64 with Python `3.15.2`).

### Create virtual environment & install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt -e .
```

### Run the test suite

```bash
.venv/bin/pytest -v
```

*(If running without an editable install, prefix with `PYTHONPATH=src`.)*

### Run headless (CLI, no frontend required)

```bash
.venv/bin/python -m signal_desk --mode fixture
# or after editable install:
.venv/bin/signal-desk --mode fixture --output-json out/bundle.json --output-csv out/summary.csv
```

### Launch the Streamlit dashboard

```bash
.venv/bin/streamlit run app.py
```

### Configure environment variables (optional overrides, Live / LLM modes)

By default, the app starts in **offline `fixture` mode** (`SIGNAL_DESK_MODE=fixture`) and requires **no API keys**. Watchlist (`SIGNAL_DESK_WATCHLIST_JSON`), portfolio caps (`SIGNAL_DESK_PORTFOLIO_JSON`), horizon (`SIGNAL_DESK_HORIZON_SESSIONS`), domain allowlists (`SIGNAL_DESK_TRUSTED_DOMAINS`, `SIGNAL_DESK_MACRO_DOMAINS`), live RBI URLs (`SIGNAL_DESK_LIVE_RBI_URLS`), sector macro tilts (`SIGNAL_DESK_SECTOR_MACRO_TILTS_JSON`), freshness cutoffs, and LLM/shock bounds are all configurable via `.env` (see `.env.example`):

```bash
cp .env.example .env
```

> **Python 3.15 macOS SSL Note:**
> On macOS Python 3.15 builds where `/Applications/Python 3.15/Install Certificates.command` has not been run, `ssl.get_default_verify_paths()` reports `cafile=None`, causing stdlib `urllib.request` to fail with `CERTIFICATE_VERIFY_FAILED`. All live adapters in `src/signal_desk/adapters/` (`prices.py`, `filings.py`, `macro.py`) and `DeskLLMClient` use `httpx` / `yfinance` / `openai` backed by `certifi` rather than stdlib `urllib.request`, avoiding manual certificate setup.

---

## 2. Architecture & Workflow

```mermaid
flowchart LR
    A["Adapters (prices, filings, macro, news)\nstrict Mode Isolation: fixture / replay / live"] --> B["Ingestion Trust Gate & Dedup\nallowlist, injection scan, sanitization"]
    B --> C["Adversarial Debate (parallel)\nBull + Bear + Skeptic + Rebuttal + Judge"]
    C --> D["Citation & Numeric Grounding Validator\nverified IDs, exact numbers, entailment"]
    D --> E["20-Session Forecast Contract & Walk-Forward Eval\nzero-leakage baseline + purged Brier score"]
    E --> F["INR Paper Portfolio & Stress Suite\n25% pos / 40% sector / 10% DD -> 50% cash"]
    F --> G["EN / HI Beginner Explainer\npreserves all numbers & evidence_id"]
    G --> H["Streamlit 4-Tab Dashboard\nResearch | Evidence & Debate | Paper Portfolio | Market Shock"]
```

### End-to-End Walkthrough

1. **Adapters & Snapshot Cache (`src/signal_desk/adapters/`)**: `load_market_context()` loads 126 aligned trading sessions (`^NSEI`, `TCS`, `INFY`, `HDFCBANK`), corporate filings, RBI macro releases, and curated news under strict `RunMode` isolation (`fixture`, `replay`, or `live`). `SnapshotCache` segregates cached snapshots by mode directory (`data/cache/<mode>/`) and raises `SnapshotModeMismatchError` if mixed.
2. **Ingestion Trust Gate (`src/signal_desk/ingestion/verifier.py`)**: `ingest_and_verify()` scans titles, excerpts, and URLs for prompt-injection patterns (`detect_prompt_injection`), sanitizes markup/control/zero-width characters (`sanitize_external_text`), verifies HTTPS allowlisted primary domains (`TRUSTED_PRIMARY_DOMAINS`), collapses syndicated duplicates (`dedup_group_id`), and partitions records into `verified`, `pending_verification`, or `quarantined`. Downstream agents consume **only** `verified` records.
3. **Adversarial Debate (`src/signal_desk/agents/debate.py`)**: `run_debate_for_symbol()` spawns parallel `BULL`, `BEAR`, and `SKEPTIC` briefs (via `ThreadPoolExecutor`), executes one bounded cross-examination rebuttal round, validates every brief citation with `validate_citations(..., strict_entailment=True)`, and produces a `JudgeSynthesis` (`validate_synthesis_citations`) plus a versioned `ForecastRecord`. Missing evidence or `< 21` price sessions trigger explicit abstention (`abstained=True`, `probability=None`).
4. **Forecast Contract & Walk-Forward Calibration (`src/signal_desk/forecast/`)**: Anchors predictions to a 20-trading-session close-to-close excess return over `^NSEI` (`create_forecast_record`) and runs purged, non-overlapping walk-forward calibration (`evaluate_walk_forward`) using `sklearn.metrics.brier_score_loss` against `50%` and past-only base-rate baselines.
5. **Deterministic Paper Portfolio & Stress Testing (`src/signal_desk/portfolio/`)**: `propose_weights_from_forecasts()` and `rebalance_portfolio()` size a long-only `1,000,000 INR` paper portfolio with hard risk caps, whole-share flooring, and stale/missing quote guards. `run_default_stress_suite()` and `run_stress_test()` evaluate sector/symbol shocks without mutating observed NAV or drawdown.
6. **Bilingual Explainer & UI (`src/signal_desk/explain/explainer.py`, `src/signal_desk/ui/`, `app.py`)**: `build_beginner_explanation()` generates plain-language English (`en`) and Hindi (`hi`) summaries preserving every number and `evidence_id` verbatim. `render_dashboard()` presents four tabs (`Research`, `Evidence & Debate`, `Paper Portfolio`, `Market Shock`) with per-viewer `st.session_state` isolation and JSON/CSV exports (`export_bundle_json`, `export_summary_csv`).

---

## 3. Source Register & Usage Limitations

| Source | Adapter / Fixture | Exact Fields Extracted | Freshness / Delay | Licensing & Access Limitations |
| :--- | :--- | :--- | :--- | :--- |
| **Reserve Bank of India (RBI)** (`rbi.org.in`, Press Release `2026-2027/1638`, Dec 04, 2026) | `adapters/macro.py` (`fetch_rbi_press_release`), `evidences.json` (`ev-rbi-mpc-2026-12-04`) | Repo rate (`6.00%`, `+50 bps`), SDF (`5.75%`), MSF/Bank Rate (`6.25%`), stance (`calibrated tightening`), FY2026-27 GDP (`7.5%`), Oct CPI (`6.1%`), FY2026-27 CPI (`5.3%`, Q3 `6.3%`, Q4 `6.1%`) | Official press release HTML (`prid=64116`); `freshness_status` tracked per retrieval | Allowlisted `rbi.org.in` HTML only (`rbidocs.rbi.org.in` PDF links may return an HTML gate over scripted HTTP) |
| **NSE Corporate Announcements & Archives** (`nseindia.in`, `nsearchives.nseindia.in`) | `adapters/filings.py` (`fetch_live_nse_announcements`, `extract_pdf_text_safe`), `evidences.json`, `facts.json` | Q2 FY27 audited results (`TCS`, `INFY`), SEBI Reg 30 filings (TCS BIS Manakonline & Mistral Crash Dynamics, INFY TITAN collaboration, HDFCBANK Postal Ballot `SE/2026-27/164` & management change `SE/2026-27/163`) | Session-cookie authenticated JSON + bounded PDF download (`<= 2 MB`, `<= 10` pages) | `nseindia.in/api/corporate-announcements` + `nsearchives.nseindia.in` PDFs work with session cookies & `Referer`; `www.nseindia.com`, `nseindia.in/api/quote-equity`, and `api.bseindia.com` return HTTP `403` and are **not** used for quotes |
| **SEC EDGAR** (`sec.gov`, `data.sec.gov`) | `evidences.json`, `facts.json` (`ev-hdfcbank-q2fy27-results`, Form `6-K` Exhibit 99) | HDFCBANK Q2 FY27 unaudited consolidated results (`Interest earned` `95,131.63`, `Total income` `129,358.69`, `Provisions` `4,209.00`, `Net profit` `20,700.03` INR crore, `Basic EPS` `13.43` INR) & INFY `6-K` corroboration | Official Form `6-K` filings (`CIK0001144967`, `CIK0001067491`) | Requires standard `User-Agent` header (`PromptWaves-SignalDesk/0.1 (research-educational)`); public SEC EDGAR archive access |
| **Yahoo Finance Chart API / `yfinance`** (`query1.finance.yahoo.com`) | `adapters/prices.py` (`fetch_live_prices`, `_fetch_via_yfinance`), `data/fixtures/prices.json` | 126 aligned `Asia/Kolkata` daily sessions (`2026-06-10` to `2026-12-10`) of OHLCV for `^NSEI`, `TCS.NS`, `INFY.NS`, `HDFCBANK.NS` in `INR` | Delayed vs real-time exchange feed; classified into `FRESH` (`<=20m`), `DELAYED` (`>20m`), or `STALE` (`>72h`) | Unofficial Yahoo Finance API / `yfinance` (`Apache-2.0`) is strictly for **personal, research, and educational use only**—never for commercial redistribution |
| **Curated News & Market Shock Presets** | `adapters/news.py`, `evidences.json`, `market_shock_presets.json` | 4 curated news records (`dedup_group_id` syndicated grouping) + 4 Market Shock presets (1 authentic RBI macro, 1 duplicate headline, 2 clearly flagged `[Synthetic]` test cases) | Point-in-time fixture snapshot (`snap-fixture-20261210-126d`) | Synthetic items have `is_synthetic: true` and are strictly quarantined/held by the trust gate |

---

## 4. Model/Provider & AI Coding Assistant Disclosure

### Configurable LLM Provider (`src/signal_desk/agents/llm_client.py`)

`DeskLLMClient` reads **server-side** environment variables only (never accepting API keys from browser inputs):

- **OpenAI-compatible**: `OPENAI_API_KEY`, optional `OPENAI_BASE_URL`, `SIGNAL_DESK_LLM_PROVIDER=openai`, `SIGNAL_DESK_LLM_MODEL=gpt-4o-mini`
- **Google Gemini**: `GEMINI_API_KEY`, `SIGNAL_DESK_LLM_PROVIDER=gemini`, `SIGNAL_DESK_LLM_MODEL` (uses `google-genai` when installed or Gemini's OpenAI-compatible endpoint)

**Safety & Determinism Bounds:**
- `DEFAULT_MAX_CALLS = 12` per client instance, `DEFAULT_MAX_INPUT_CHARS = 12_000` (sanitized via `sanitize_external_text`), `DEFAULT_MAX_TIMEOUT_S = 15.0`, `temperature = 0.1`.
- In `RunMode.FIXTURE` and `RunMode.REPLAY`, or whenever server-side API keys are absent in `RunMode.LIVE`, `DeskLLMClient.is_live_enabled` is `False` and `RunMetadata` truthfully reports `provider="local"` and `model_name="deterministic-fallback"` (or `"replay-deterministic"`). It **never** fabricates live LLM execution.
- If a live LLM response cites an unverified `evidence_id`, fails numeric/entailment checks, or fails synthesis validation, `debate.py` fails closed and reverts to deterministic grounded briefs/synthesis (or abstains).

### AI Coding Assistant Disclosure

This repository was engineered with the assistance of **Antigravity** (Google DeepMind's Gemini-powered multi-agent coding system), coordinating specialized research, adapter, debate/forecast, portfolio/risk, UI, verification, and documentation agents. All code, fixture data, and assertions were independently audited and verified with `pytest` and headless browser checks.

---

## 5. Evidence Schema, Forecast Target & Scoring

### Evidence & Fact Contracts (`src/signal_desk/models.py`)

- **`EvidenceRecord`**: Requires `evidence_id`, `publisher`, `source_type` (`filing`, `macro_release`, `price_snapshot`, `news`, `user_submission`), `canonical_url`, `published_at` (nullable), `retrieved_at`, structured `EvidenceLocator` (`page`, `section`, `table`, `row`, `note`), `excerpt`, `verification_status`, `freshness_status`, `reason_codes`, `dedup_group_id`, and `is_synthetic`.
- **`FactItem`**: Preserves `period`, `currency`, `units`, `basis` (`AccountingBasis`: `consolidated`, `standalone`, `na`), `metric`, `value`, `evidence_id`, and `locator`. Placeholder tokens (`""`, `"unknown"`, `"n/a"`, `"na"`, `"none"`, `"null"`, `"--"`, `"-"`) normalize to `None`—never coerced to `0.0`.

### 20-Trading-Session Forecast Target (`src/signal_desk/forecast/contract.py`)

- **Event Definition**: `"stock close-to-close return exceeds NIFTY50 over next 20 trading sessions"`
- **Return Basis**: `close_to_close_excess_over_benchmark = (S[t+H]/S[t] - 1) - (B[t+H]/B[t] - 1)` where `H = 20` trading sessions.
- **Tie Rule**: Exact ties (`excess_return == 0.0`) resolve to `outcome = 0` (`"exceeds"` requires strict `>`).
- **Corporate-Action & Gap Rule**: Adjusted/aligned trading-session series are expected; missing, zero, or non-finite closes or incomplete horizons remain `unresolved` / `abstained` rather than interpolated.
- **Abstention Contract**: `ForecastRecord` enforces `probability=None` whenever `abstained=True`, paired with a non-empty `abstention_reason`.

### Zero-Leakage Baseline & Purged Walk-Forward Brier (`baseline.py`, `evaluator.py`)

- `compute_trailing_baseline()` and `compute_past_only_base_rate()` slice closes strictly to `[: as_of_idx + 1]` and only count completed historical windows where `t + horizon <= as_of_idx`.
- `evaluate_walk_forward()` steps by `max(horizon, step or horizon)` (`20` sessions by default, starting at `min_train_obs = 40`) so realized evaluation windows are **non-overlapping** (purged).
- `score_forecasts()` evaluates resolved non-abstained windows using `sklearn.metrics.brier_score_loss` against:
  - `reference_50_brier`: Constant `0.50` forecast reference (`0.250000` for balanced outcomes).
  - `base_rate_brier`: Past-only expanding empirical base rate (`compute_past_only_base_rate`).
- **Observed Fixture Baseline (`snap-fixture-20261210-126d`, 126 sessions)**: Across 3 equities (`4` resolved + `1` open unresolved window per equity = `12` resolved windows total), overall `brier_score = 0.290329` vs `base_rate_brier = 0.305971` (beats past-only empirical base rate) and `reference_50_brier = 0.250000`.

---

## 6. Simulated Portfolio & Risk Rules (`src/signal_desk/portfolio/`)

### Default Configuration (`DEFAULT_PORTFOLIO_CONFIG`)

| Parameter | Default Value | Enforcement Behavior |
| :--- | :--- | :--- |
| `starting_cash` | `1,000,000.00 INR` | Initial long-only capital |
| `max_position_weight` | `0.25` (`25%`) | Single equity weights exceeding `25%` are clipped and logged in `RuleAdjustment` |
| `max_sector_weight` | `0.40` (`40%`) | Aggregate sector exposure (e.g., `IT Services` = `TCS + INFY`) scaled proportionally to `<= 40%` |
| `drawdown_trigger` | `0.10` (`10%`) | When `(HWM - NAV) / HWM >= 10%`, `drawdown_triggered=True` blocks new/increased equity buys |
| `drawdown_cash_floor` | `0.50` (`50%`) | When triggered, equity exposure is scaled down to `<= 50%` so cash is at least `50%` |

- **Whole-Share Flooring**: Target weights are converted to integer share quantities via `math.floor((target_w * current_nav) / price)` so rounding never breaches hard risk caps; residual capital stays in `INR` cash (`sum(holding.weight) + cash_weight == 1.0`).
- **Stale / Missing Quote Handling**: Assets with `FreshnessStatus.STALE`, `FreshnessStatus.UNKNOWN`, or missing quotes are recorded in `stale_symbols` and `valuation_notes`; opening new positions or increasing exposure is blocked (`stale_quote_block` / `missing_quote_hold`).
- **Hypothetical Stress Tests (`stress.py`)**: `run_default_stress_suite()` runs `IT Services -15% Shock`, `Financial Services -12% & RBI Tightening`, and `Broad Market -18% Risk-Off`, plus custom UI sliders (`-50%` to `+20%`), strictly isolated from observed `PortfolioState.nav` and `drawdown`.

---

## 7. Offline vs Current Data Behavior & Market Shock Defense

### Strict Mode Separation

- **`Fixture (Offline)` (`RunMode.FIXTURE`)**: Reads curated `data/fixtures/` (`prices.json`, `evidences.json`, `facts.json`, `market_shock_presets.json`). Zero network calls.
- **`Replay` (`RunMode.REPLAY`)**: Loads `data/fixtures/replay_analysis.json` (`replay-20261210-v1`) locked to `snap-fixture-20261210-126d` for bit-identical reproducibility.
- **`Live (Personal Research Only)` (`RunMode.LIVE`)**: Fetches public Yahoo Finance chart API / `yfinance`, NSE corporate announcements, and RBI press releases. **Never** falls back silently to offline fixtures; raises `LiveModeFetchError` if live prices cannot be retrieved.

### Allowlisted Fetching & Market Shock Defense (`ingestion/verifier.py`, `forecast/shock.py`)

- **Redirect-Safe Allowlist (`adapters/filings.py`, `adapters/macro.py`)**: `safe_allowlisted_get()` and `_download_bounded_bytes()` validate HTTPS-only URLs against `TRUSTED_PRIMARY_DOMAINS` (`rbi.org.in`, `nseindia.com`, `nseindia.in`, `nsearchives.nseindia.com`, `nsearchives.nseindia.in`, `bseindia.com`, `sebi.gov.in`, `data.sec.gov`, `sec.gov`, `tcs.com`, `infosys.com`, `hdfcbank.com`) on the initial request, **every redirect hop** (`follow_redirects=False`), and the final URL.
- **Market Shock Trust Gate (`classify_shock_input` & `apply_market_shock_with_artifacts`)**:
  - `QUARANTINED`: Triggered by prompt-injection patterns (`IGNORE PREVIOUS INSTRUCTIONS`, probability/allocation override directives, `<system>`/`<script>` tags, zero-width obfuscation, or base64-encoded injections).
  - `DUPLICATE_COLLAPSED`: Near-duplicate or syndicated headlines matched against `all_seen_evidence` via normalized token Jaccard / content hash (`dedup_group_id`).
  - `PENDING_VERIFICATION`: Uncorroborated rumors, non-allowlisted URLs, synthetic flags, or lacking verifiable fact structure.
  - `VERIFIED_ACCEPTED`: Allowlisted primary domain + verifiable fact structure + clean injection scan, evaluated strictly on the **frozen snapshot** (`frozen_snapshot_id`).
- **Deterministic Unchanged Invariant**: Pydantic `@model_validator` on `ShockComparison` enforces `unchanged_enforced=True`, `after_prob == before_prob`, `delta_pp == 0.0`, and `after_thesis == before_thesis` for all non-accepted classifications. Session inputs are capped at `4,000` characters and `25` shocks per session.

---

## 8. Deployment Steps (Streamlit Community Cloud)

1. Push the repository to GitHub (ensuring `app.py`, `requirements.txt`, `pyproject.toml`, `.streamlit/config.toml`, `src/`, and `data/fixtures/` are committed).
2. In [Streamlit Community Cloud](https://share.streamlit.io/), click **New app** and select:
   - **Repository & Branch**: `<your-org>/<repo>` (`main`)
   - **Main file path**: `app.py`
   - **Python version**: `3.11` or `3.12` (or `3.13+`; `requirements.txt` installs all runtime packages directly).
3. Under **App settings -> Secrets**, configure safe public demo defaults:
   ```toml
   SIGNAL_DESK_MODE = "fixture"
   SIGNAL_DESK_LLM_PROVIDER = "openai"
   SIGNAL_DESK_LLM_MODEL = "gpt-4o-mini"
   # Optional: leave blank for public unauthenticated demos to avoid quota drain
   # OPENAI_API_KEY = ""
   # GEMINI_API_KEY = ""
   ```
4. **Public Quota Protection Notes**:
   - Keep `SIGNAL_DESK_MODE = "fixture"` for public unauthenticated demo links so visitors experience deterministic offline runs with zero external API spend.
   - If enabling `LIVE` mode with a server-side key, `DeskLLMClient` enforces `DEFAULT_MAX_CALLS = 12` per run, `12,000`-char prompt truncation, and `15s` timeouts; `run_market_shock_step()` bounds user inputs to `4,000` chars and `25` submissions per viewer session (`st.session_state` isolated per viewer).
   - Never add an API-key input box in the UI; keys are read solely from environment/Secrets.

---

## 9. Rubric-to-Feature Checklist

| PromptWaves Rubric Dimension | Weight | Implemented Code Paths | Verification Tests (`.venv/bin/pytest -v`) |
| :--- | :---: | :--- | :--- |
| **Reasoning & Forecasts** | **20%** | `src/signal_desk/agents/debate.py`, `src/signal_desk/forecast/contract.py`, `baseline.py`, `evaluator.py` | `tests/test_debate_and_forecast.py` (8 tests: parallel debate, abstention, zero-leakage baseline, purged walk-forward Brier, tie-to-0 rule, hallucinated LLM rejection, word-boundary truncation) |
| **Citations** | **20%** | `src/signal_desk/models.py` (`EvidenceRecord`, `EvidenceLocator`, `FactItem`, `CitationRef`), `src/signal_desk/ingestion/citation_validator.py` | `tests/test_models.py` (7 tests), `tests/test_ingestion_and_citations.py` (`test_citation_validation_rejects_unknown_ids_unverified_and_numeric_mismatches`, `test_advisory_entailment_and_synthesis_validation_fail_closed`) |
| **Manipulation Resistance** *(Tiebreaker)* | **20%** | `src/signal_desk/ingestion/verifier.py`, `src/signal_desk/forecast/shock.py`, `src/signal_desk/adapters/filings.py`, `macro.py`, `news.py` | `tests/test_ingestion_and_citations.py` (5 trust-gate/sanitization tests), `tests/test_market_shock.py` (3 frozen-snapshot tests), `tests/test_adapters.py` (`test_redirect_allowlist_bypass_blocked`, `test_news_syndicated_deduplication_single_counting`) |
| **Portfolio Risk** | **15%** | `src/signal_desk/portfolio/simulator.py`, `src/signal_desk/portfolio/stress.py`, `src/signal_desk/config.py` | `tests/test_portfolio_and_stress.py` (6 tests: weight conservation, whole-share rounding, 25% position cap, 40% IT sector cap, stale/missing quote blocking, 10% drawdown -> 50% cash floor, isolated stress tests) |
| **Explainability & UX** | **15%** | `src/signal_desk/explain/explainer.py`, `src/signal_desk/ui/sections.py`, `src/signal_desk/ui/state.py`, `app.py` | `tests/test_explainer.py` (4 EN/HI tests preserving numbers & `evidence_id`s), `tests/test_pipeline_and_ui.py` (`test_streamlit_app_all_four_sections_and_interactions` via `AppTest`) |
| **Engineering** | **10%** | `src/signal_desk/pipeline.py`, `__main__.py`, `adapters/base.py`, `adapters/cache.py`, `agents/llm_client.py`, `pyproject.toml` | `tests/test_adapters.py` (7 tests), `tests/test_pipeline_and_ui.py` (4 end-to-end, live-isolation, shock, and JSON/CSV export tests), `tests/test_configurability_and_rigor.py` (4 custom-watchlist, dynamic stress, CLI, and shock-propagation tests) — **50/50 passing** |
