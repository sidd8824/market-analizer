# PromptWaves Submission Checklist (`Signal in the Noise`)

> **Important Schedule Check:**
> Confirm the active submission deadline on your Hack2Skill / Devfolio event dashboard—the PromptWaves working brief specifies an **8:00 p.m. IST** working cutoff, whereas the event handbook lists **10:00 p.m. IST**. Aim to complete all manual submissions prior to **8:00 p.m. IST**.

---

## 1. Ready in Repository (Verified)

- [x] **Multi-sector Indian watchlist & benchmark**: `TCS`, `INFY` (`IT Services`), `HDFCBANK` (`Financial Services`) vs `^NSEI` (NIFTY 50) configured in `src/signal_desk/config.py`.
- [x] **126-session aligned offline price fixture**: `data/fixtures/prices.json` (`2026-06-10` to `2026-12-10`, `snap-fixture-20261210-126d`, `is_synthetic: false`).
- [x] **Verified primary-source evidence & structured facts**: `data/fixtures/evidences.json` (`13` records across RBI MPC `2026-2027/1638`, NSE Q2 FY27 & Reg 30 filings, SEC EDGAR Form 6-K, and deduplicated wire news) and `data/fixtures/facts.json` (`24` facts with `period`, `currency`, `units`, `basis`).
- [x] **Strict mode & cache isolation**: `RunMode.FIXTURE`, `RunMode.REPLAY` (`data/fixtures/replay_analysis.json`), and `RunMode.LIVE` (`LiveModeFetchError` on failure, never silently mixing offline fixtures) + `SnapshotCache` mode segregation.
- [x] **Allowlisted ingestion & Market Shock trust gate**: Redirect-safe HTTPS allowlisting (`safe_allowlisted_get`), bounded PDF extraction (`<= 2 MB`, `<= 10` pages), prompt-injection quarantine, unverified rumor hold, duplicate collapse, and frozen-snapshot `ShockComparison` invariants (`data/fixtures/market_shock_presets.json`).
- [x] **Adversarial debate & strict citation grounding**: Parallel `BULL`/`BEAR`/`SKEPTIC` briefs, bounded rebuttal round, `JudgeSynthesis`, `validate_citations(..., strict_entailment=True)`, and `validate_synthesis_citations()` with deterministic fallback & explicit abstention.
- [x] **20-session forecast contract & purged walk-forward evaluation**: Zero-leakage trailing baseline (`baseline.py`) and non-overlapping walk-forward `brier_score_loss` vs `50%` and past-only base rate (`evaluator.py`).
- [x] **Deterministic INR paper portfolio & isolated stress suite**: `1,000,000 INR` starting cash, `25%` position cap, `40%` sector cap, `10%` drawdown trigger enforcing `50%` cash floor, stale/missing quote guards, whole-share flooring, and non-mutating sector/symbol stress tests.
- [x] **Bilingual EN/HI explainer & 4-tab Streamlit UI**: `src/signal_desk/explain/explainer.py`, `src/signal_desk/ui/`, `app.py`, `.streamlit/config.toml`, JSON/CSV exports (`export_bundle_json`, `export_summary_csv`).
- [x] **Headless CLI & Automated test suite passing**: `.venv/bin/python -m signal_desk --mode fixture` runs standalone without Streamlit; `.venv/bin/pytest -v` -> **`50 passed`** across all 9 test modules (`tests/test_*.py`), including custom non-default watchlist/benchmark/sector end-to-end coverage.
- [x] **Documentation & demo artifacts**: `README.md`, `docs/demo_outline.md`, `docs/SUBMISSION_CHECKLIST.md`, `.env.example`, `requirements.txt`, `pyproject.toml`.

---

## 2. Manual User Actions Required Before Submission

- [ ] **Push repository to GitHub (remote)**: Review merged `main` branch locally, verify clean working tree, and `git push` to your public/submission GitHub repository.
- [ ] **Deploy public Streamlit Community Cloud app**:
  - Connect the GitHub repository on [share.streamlit.io](https://share.streamlit.io/) with main file `app.py`.
  - Set Streamlit Secrets to `SIGNAL_DESK_MODE = "fixture"` (recommended for public unauthenticated demos so no API quota can be drained).
  - Verify the public URL loads cleanly and save the **Public Streamlit App URL**.
- [ ] **Record ~2-minute demo video**:
  - Follow `docs/demo_outline.md` (TCS `Research` tab -> `Evidence & Debate` locator & debate -> `Market Shock` presets 1/2/3/4 -> `Paper Portfolio` risk caps & custom stress test -> JSON/CSV export).
  - Upload/host the recording (e.g., unlisted YouTube, Loom, or Google Drive with public view access) and verify playback.
- [ ] **Prepare personal profile link**: Have your **LinkedIn profile URL** ready for the submission form.
- [ ] **Submit on Hack2Skill & Devfolio**:
  - Submit the GitHub repository URL, public Streamlit Community Cloud URL, ~2-minute demo video link, project summary/disclaimer, and LinkedIn profile URL on **both** Hack2Skill and Devfolio before the **8:00 p.m. IST** working cutoff (and double-check confirmation receipts).
