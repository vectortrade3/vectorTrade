# VectorTrade Backend Reliability & Execution Overhaul Plan (v2)
**Scope:** Local-First Development & Testing of **Offline App** (Deterministic Signal Generation, Validation, Sorting & Filtering) and **Online App** (Option 3: Idempotent State-Locked Synthetic Monitor, ₹100K Clean Start, Startup Reconciliation).  
*(Note: UI/UX redesign is intentionally excluded from this plan and will be executed separately in a dedicated UI phase.)*

---

## Global Architecture & Engineering Strategy

### Core Coding Principles
1. **Deterministic & Reproducible:** Eliminate non-deterministic ordering, random tie-breaking, and unguarded fallback values. Every run on identical market data must produce identical sorted/filtered signals.
2. **Idempotent State Machine (Online Execution):** Never act first and check later. Every order transition must acquire an atomic MongoDB lock (`find_one_and_update`) **before** calling MegaBull APIs.
3. **Fail-Closed Risk Guards:** If geometry (`SL`, `Target`, `Entry`), capital limit (₹100,000), or live price feed is invalid/stale, **block** execution rather than placing a wrong order.
4. **Local-First Verification:** All 4 phases are developed and verified 100% locally against unit tests and a local server + **Headless Chromium (Playwright)** before any cloud/Oracle deployment.

### Mandatory Dual-Verification Gate (Required After Every Phase)
No phase may be marked complete until **both** verification gates pass:
1. **Gate 1 — AI Code Review & Strict Automated Testing:**
   - Static/logic audit for race conditions, duplicate-order paths, NaN/None guards, and leakage.
   - All unit & integration tests (`python -m unittest ...`) pass with **0 failures** and **0 skipped assertions**.
2. **Gate 2 — Headless Chromium (Playwright) Live Verification:**
   - Start local app server (`offline/app.py` or `online/app.py` in local test/dev mode), launch **Headless Chromium via Playwright**, navigate through all relevant routes/APIs, verify DOM data consistency, HTTP 200 status, and **0 browser console/network errors**.

---

## Phase 1: Offline App — Deterministic Signal Generation & Geometry Validation
**Goal:** Fix why the offline app produces wrong/random orders and ensure every generated setup is mathematically valid, deterministic, and strictly aligned with active strategy rules.

### 1.1 Exact Updates Required
* **`offline/daily_analyzer.py`**:
  * **Eliminate Random/Noisy Scoring Overrides:** Fix `_train_single_stock_temp_model()` and `process_per_stock_temporary_validation_and_confluence()` so temporary per-stock scores are strictly deterministic (`random_state=42`, sorted feature columns, sorted input rows by `Date`) and never override or corrupt primary calibrated XGBoost probabilities.
  * **Strict Trade Geometry Validator (`validate_trade_geometry()`):** Enforce before finalizing any setup:
    * **LONG:** `0 < sl_price < entry_price < target_price` and `risk = entry_price - sl_price > 0`, `reward / risk >= 1.5`.
    * **SHORT:** `0 < target_price < entry_price < sl_price` and `risk = sl_price - entry_price > 0`, `reward / risk >= 1.5`.
    * Reject any setup with `NaN`, `0`, negative prices, or stale dates (> 5 trading sessions old for active setups).
  * **Deterministic Deduplication:** If the same symbol triggers in multiple strategies on the same date, merge cleanly into a single confluence record (`is_multi_strategy = True`) instead of emitting duplicate/conflicting orders.
* **`offline/data_cleaner.py` & `offline/feature_generator.py`**:
  * Ensure OHLCV rows are sorted ascending by `Date` and deduplicated before indicator calculation so rolling MAs/RSI/ATR never shift randomly.

### 1.2 Constraints
* Do **not** modify `5_year_data/raw/` historical files in-place during tests.
* Do **not** enable Pair Trading for paper-account execution (keep Pair Trading data-only).
* Keep execution time of `run_daily_analysis_pipeline()` under 45 seconds locally.

### 1.3 Phase 1 Verifications
1. **Code & Unit Tests (`tests/test_offline_determinism.py`):**
   * Run `scan_all_constituents` twice on identical data and assert **100% byte-identical** trade lists.
   * Assert 0 trades violate Long/Short SL/Target geometry or contain duplicate `(symbol, date)` pairs.
   * AI Code Review check for determinism and edge-case NaN handling.
2. **Headless Chromium (Playwright) Check:**
   * Launch `offline/app.py` locally, open Headless Chromium to `/` and `/orders`, verify analyzed trade counts, valid SL/Target/Entry values in the rendered table, and 0 console errors.

---

## Phase 2: Offline App — Strict Sorting, Multi-Stage Filtering & Clean MongoDB Sync
**Goal:** Ensure stocks sent to the online app are strictly filtered, ranked by quality/win-rate, and sorted deterministically using the interactive filter pipeline before syncing to MongoDB.

### 2.1 Exact Updates Required
* **`online/services/filter_pipeline_service.py` & `offline/daily_analyzer.py`**:
  * **Enforce Pipeline Execution Order:** Ensure `filter_pipeline_service.apply_pipeline()` is the single source of truth for filtering and sorting `armed_trades` before `MongoSyncer.sync_trades()`.
  * **Strict Quality Gate & Tie-Breaking:**
    * Filter out setups below configured ML win-probability floor (e.g., `ml_win_prob >= 0.55` or active threshold from `models_state.json`).
    * Deterministic sort key: `(-confluence_priority, -quality_score, -ml_win_prob, symbol_asc)` so top high-conviction setups always appear first, with alphabetical tie-breaking.
  * **Payload Cap:** Limit synced `ARMED` candidates to the top $N$ qualified setups per session so low-quality tail trades never leak into the execution queue.
* **`offline/mongo_syncer.py`**:
  * **Atomic Session Sync:** Mark stale `ARMED` orders from previous expired sessions as `EXPIRED` before upserting today's filtered/sorted setups.
  * Log exact count of filtered-out vs. synced trades in `data_store/task_logs.json`.

### 2.2 Constraints
* MongoDB sync must remain idempotent: running `sync_trades` twice for the same session date must not create duplicate documents in `signals_watchlist`.
* Preserve user-configured stage order in `filter_pipeline_service` (start and final list fixed; middle stages reorderable).

### 2.3 Phase 2 Verifications
1. **Code & Unit Tests (`tests/test_offline_filter_sync.py`):**
   * Test custom filter stage reordering, quality-floor rejection, multi-strategy confluence priority, and deterministic alphabetical tie-breaking.
   * Verify `MongoSyncer` idempotency (running twice yields same document count).
2. **Headless Chromium (Playwright) Check:**
   * Open local offline & online `/orders` and filter-map UI in Headless Chromium; reorder filter stages via UI/API, verify rendered stock list order updates deterministically, and confirm 0 console/API errors.

---

## Phase 3: Online App — Option 3 Idempotent State-Locked Execution & ₹100K Clean Start
**Goal:** Eliminate duplicate/extra entry orders, double-selling, and wrong-qty orders by implementing an atomic MongoDB state machine and enforcing the ₹100,000 clean capital cap.

### 3.1 Exact Updates Required
* **`online/services/live_sync_worker.py`**:
  * **Atomic Entry Lock (Fixes Duplicate Buys):**
    * Replace plain `col_staged.find(...)` + `place_order(..., enforce_duplicate_check=False)` with atomic `col_staged.find_one_and_update({"_id": s_id, "status": {"$in": ["STAGED_OFFMARKET", "AMO"]}}, {"$set": {"status": "ENTRY_SUBMITTED", "locked_at": timestamp_str}})`.
    * Only the worker tick that successfully acquires `ENTRY_SUBMITTED` may call `megabull_service.place_order()`.
    * On broker success → transition to `RUNNING` / `PENDING`. On definite broker rejection → transition to `REJECTED` (do not infinitely retry). On timeout/unknown → transition to `NEEDS_RECONCILIATION`.
  * **Persistent Exit Lock (Fixes Double Selling):**
    * Replace in-memory `self._exiting_symbols` with atomic MongoDB state transition `RUNNING` → `EXIT_SUBMITTED` **before** calling `megabull_service.place_order()` for SL or Target square-off.
    * Remove `enforce_duplicate_check=False` where unsafe; guard every exit by checking live MegaBull holding qty > 0 first.
  * **Poll Interval & Concurrency Lock:**
    * Set `interval_seconds = 12` (10–15s sweet spot) and wrap `tick()` in a non-reentrant `threading.Lock` / `asyncio.Lock` so two ticks can never overlap.
* **`online/services/risk_calculator.py`**:
  * **Clean ₹100,000 (`100000.0`) Capital Enforcement:**
    * Configure default/active `custom_capital_limit = 100000.0` (₹1 Lakh) so position sizing, max per-trade allocation (e.g., 10%–15% cap = ₹10K–₹15K per stock), and daily budget strictly respect ₹100K even if MegaBull account balance shows higher virtual cash.

### 3.2 Constraints
* **Never** place live orders during unit tests — mock `megabull_service.place_order` in all automated tests.
* **Never** auto-trade Pair Trading signals on MegaBull (remains data-only).

### 3.3 Phase 3 Verifications
1. **Code & Unit Tests (`tests/test_online_idempotency.py`):**
   * Simulate concurrent `tick()` calls and slow broker responses (>12s); assert `place_order` is called **strictly once** per staged order.
   * Simulate SL/Target trigger followed by server restart; assert `EXIT_SUBMITTED` lock prevents double-selling.
   * Verify `risk_calculator` strictly caps total deployed capital at ₹100,000.
2. **Headless Chromium (Playwright) Check:**
   * Launch `online/app.py` locally, log in via Headless Chromium, navigate to `/orders`, `/plan`, and `/megabull`, verify ₹100,000 capital limit display, staged/confirmed order states, and 0 console/500 errors.

---

## Phase 4: Online App — Reliable Synthetic SL/Target Monitor & Startup Reconciliation
**Goal:** Fix missed SL/Target triggers caused by stale/failed price fetches and ensure server restarts reconcile open MegaBull holdings with MongoDB before any trading action.

### 4.1 Exact Updates Required
* **`online/services/live_sync_worker.py` — Startup Reconciliation (`reconcile_startup_state()`):**
  * Run automatically once on worker startup (before the first `tick()` loop) and whenever `NEEDS_RECONCILIATION` records exist:
    1. Fetch live holdings and open/recent orders from `megabull_service`.
    2. Match against MongoDB `staged_orders`:
       * If MegaBull holds a stock marked `ENTRY_SUBMITTED` or `STAGED_OFFMARKET` → promote to `RUNNING` with actual fill price and re-anchor Target/SL geometry.
       * If MongoDB marks a stock `RUNNING` or `EXIT_SUBMITTED` but MegaBull holding qty is `0` → promote to `COMPLETED` and record exit metadata.
       * If MegaBull holds an orphan stock not tracked in MongoDB → create a tracked `RUNNING` record with default protective SL/Target so it is never left unprotected.
* **`online/services/live_sync_worker.py` & `online/services/megabull_service.py` — Dual-Source Live Price Feed:**
  * Remove dangerous fallback `ltp = ... or entry_px` during SL/Target evaluation (falling back to `entry_px` masks real price drops!).
  * Implement **Primary Price Source** (MegaBull live holding LTP / quote API) + **Backup Price Source** (`yfinance` fast quote / NSE fallback) with freshness timestamp check (`max_age <= 60s`).
  * Only evaluate SL/Target trigger when `ltp > 0` is fresh; log a warning if both feeds fail rather than silently using `entry_px`.
  * **Bracket Order Free-Tier Guard:** Explicitly skip remote `LIMIT`/`SL` bracket API calls when MegaBull account is on `FREE` tier so Free-tier rejections don't spam logs or corrupt `brackets_placed` state — rely cleanly on the locked synthetic monitor.

### 4.2 Constraints
* Reconciliation must complete cleanly even if MegaBull has 0 holdings (fresh clean start tomorrow).
* Price feed fallback must never block the main FastAPI event loop (run blocking HTTP calls via `asyncio.to_thread` / threadpool).

### 4.3 Phase 4 Verifications
1. **Code & Unit Tests (`tests/test_online_reconciliation_sl_tp.py`):**
   * Test startup reconciliation across all 3 scenarios (orphan holding, timeout recovery `ENTRY_SUBMITTED -> RUNNING`, already-closed `RUNNING -> COMPLETED`).
   * Test SL hit when primary MegaBull price fails and backup feed provides the drop price.
   * Test stale/missing price (`ltp=0`) safely skips trigger instead of falling back to `entry_px`.
2. **Headless Chromium (Playwright) Check:**
   * Launch `online/app.py` locally with mocked/clean ₹100K state, run Headless Chromium across `/`, `/orders`, `/plan`, `/megabull`, `/megabull/report`, and `/strategies`; verify live sync status indicator, clean 0-holding state, API `/api/sync/status` & `/api/prices/live` health, and 0 console/network errors.

---

## Execution Order Summary
1. **Phase 1:** Offline determinism + geometry validation → Gate 1 (Code Review + Unit Tests) → Gate 2 (Headless Chromium Playwright).
2. **Phase 2:** Offline strict sorting/filtering + atomic MongoDB sync → Gate 1 → Gate 2.
3. **Phase 3:** Online Option 3 atomic MongoDB state locks + ₹100K cap → Gate 1 → Gate 2.
4. **Phase 4:** Online startup reconciliation + dual-source SL/Target monitor → Gate 1 → Gate 2.
5. *(After all 4 backend phases pass locally)* Separate UI/UX redesign phase, followed by Oracle Cloud deployment.
