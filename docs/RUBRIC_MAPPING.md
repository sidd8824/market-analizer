# Technical Reference, Source Register & Rubric Mapping

Detailed schema contracts, primary-source register, and PromptWaves "Signal in the Noise" technical mapping for **Signal Desk**.

---

## 1. Source Register & Usage Limitations

| Source | Adapter / Fixture | Exact Fields Extracted | Freshness / Delay | Licensing & Access Limitations |
| :--- | :--- | :--- | :--- | :--- |
| **Reserve Bank of India (RBI)** (`rbi.org.in`, Press Release `2026-2027/1638`, Dec 04, 2026) | `adapters/macro.py` (`fetch_rbi_press_release`), `evidences.json` (`ev-rbi-mpc-2026-12-04`) | Repo rate (`6.00%`, `+50 bps`), SDF (`5.75%`), MSF/Bank Rate (`6.25%`), stance (`calibrated tightening`), FY2026-27 GDP (`7.5%`), Oct CPI (`6.1%`), FY2026-27 CPI (`5.3%`, Q3 `6.3%`, Q4 `6.1%`) | Official press release HTML (`prid=64116`); `freshness_status` derived from `published_at` | Allowlisted `rbi.org.in` HTML only (`rbidocs.rbi.org.in` PDF links may return an HTML gate over scripted HTTP) |
| **NSE Corporate Announcements & Archives** (`nseindia.in`, `nsearchives.nseindia.in`) | `adapters/filings.py` (`fetch_live_nse_announcements`, `extract_pdf_text_safe`), `evidences.json`, `facts.json` | Q2 FY27 audited results (`TCS`, `INFY`), SEBI Reg 30 filings (`TCS`, `INFY`, `HDFCBANK`) | Session-cookie authenticated JSON + bounded PDF download (`<= 2 MB`, `<= 10` pages) | `nseindia.in/api/corporate-announcements` + `nsearchives.nseindia.in` PDFs require session cookies & `Referer`; `www.nseindia.com`, `nseindia.in/api/quote-equity`, and `api.bseindia.com` return HTTP `403` |
| **SEC EDGAR** (`sec.gov`, `data.sec.gov`) | `evidences.json`, `facts.json` (`ev-hdfcbank-q2fy27-results`, Form `6-K` Exhibit 99) | HDFCBANK Q2 FY27 unaudited consolidated results (`Interest earned` `95,131.63`, `Total income` `129,358.69`, `Provisions` `4,209.00`, `Net profit` `20,700.03` INR crore, `Basic EPS` `13.43` INR) & INFY `6-K` | Official Form `6-K` filings (`CIK0001144967`, `CIK0001067491`) | Requires standard `User-Agent` header (`PromptWaves-SignalDesk/0.1 (research-educational)`) |
| **Yahoo Finance Chart API / `yfinance`** (`query1.finance.yahoo.com`) | `adapters/prices.py` (`fetch_live_prices`, `_fetch_via_yfinance`), `data/fixtures/prices.json` | 126 aligned `Asia/Kolkata` daily sessions (`2026-06-10` to `2026-12-10`) of OHLCV + `adjclose` for `^NSEI`, `TCS.NS`, `INFY.NS`, `HDFCBANK.NS` in `INR` | Delayed vs real-time exchange feed; `FRESH` (`<=20m`), `DELAYED` (`>20m`), `STALE` (`>72h`) | Unofficial Yahoo Finance API / `yfinance` (`Apache-2.0`) is strictly for **personal, research, and educational use only** |
| **Curated News & Market Shock Presets** | `adapters/news.py`, `evidences.json`, `market_shock_presets.json` | 4 curated news records (`dedup_group_id` syndicated grouping) + 4 Market Shock presets (authentic RBI macro, duplicate headline, 2 `[Synthetic]` test cases) | Point-in-time snapshot (`snap-fixture-20261210-126d`) | Synthetic items have `is_synthetic: true` and are strictly quarantined or held pending verification |

---

## 2. Schemas & Contracts (`src/signal_desk/models.py`)

- **`EvidenceRecord`**: `evidence_id`, `publisher`, `source_type` (`filing`, `macro_release`, `price_snapshot`, `news`, `user_submission`), `canonical_url`, `published_at` (nullable), `retrieved_at`, `EvidenceLocator` (`page`, `section`, `table`, `row`, `note`), `excerpt`, `verification_status`, `freshness_status`, `reason_codes`, `dedup_group_id`, `is_synthetic`.
- **`FactItem`**: Preserves `period`, `currency`, `units`, `basis` (`consolidated`, `standalone`, `na`), `metric`, `value`, `evidence_id`, and `locator`. Unknown placeholder tokens normalize to `None`.
- **`ForecastRecord`**: Target `"stock close-to-close return exceeds <benchmark> over next <H> trading sessions"`; `abstained=True` enforces `probability=None` with non-empty `abstention_reason`. Ties (`excess_return <= 1e-12`) resolve to `0`.
- **`ShockComparison`**: Enforces `unchanged_enforced=True`, `after_prob == before_prob`, `delta_pp == 0.0`, and `after_thesis == before_thesis` for `pending_verification`, `quarantined`, and `duplicate_collapsed`.

---

## 3. PromptWaves Rubric-to-Code Map

| Rubric Area | Weight | Code Paths | Test Coverage |
| :--- | :---: | :--- | :--- |
| **Reasoning & Forecasts** | **20%** | `src/signal_desk/agents/debate.py`, `forecast/{contract,baseline,evaluator}.py` | `tests/test_debate_and_forecast.py`, `tests/test_configurability_and_rigor.py` |
| **Citations** | **20%** | `src/signal_desk/models.py`, `src/signal_desk/ingestion/citation_validator.py` | `tests/test_models.py`, `tests/test_ingestion_and_citations.py` |
| **Manipulation Resistance** *(Tiebreaker)* | **20%** | `src/signal_desk/ingestion/verifier.py`, `forecast/shock.py`, `adapters/{filings,macro,news}.py` | `tests/test_ingestion_and_citations.py`, `tests/test_market_shock.py`, `tests/test_adapters.py` |
| **Portfolio Risk** | **15%** | `src/signal_desk/portfolio/{simulator,stress}.py`, `src/signal_desk/config.py` | `tests/test_portfolio_and_stress.py` |
| **Explainability & UX** | **15%** | `src/signal_desk/explain/explainer.py`, `src/signal_desk/ui/{sections,state}.py`, `app.py` | `tests/test_explainer.py`, `tests/test_pipeline_and_ui.py` |
| **Engineering** | **10%** | `src/signal_desk/pipeline.py`, `__main__.py`, `adapters/{base,cache}.py`, `agents/llm_client.py` | `tests/test_adapters.py`, `tests/test_pipeline_and_ui.py`, `tests/test_configurability_and_rigor.py` |

---

## 4. AI Coding Assistant Disclosure

This repository was engineered with the assistance of **Antigravity** (Google DeepMind's Gemini-powered multi-agent coding system), coordinating research, adapter, debate/forecast, portfolio/risk, UI, verification, and adversarial critique agents. All code and assertions are verified by the automated `pytest` suite and GitHub Actions CI.
