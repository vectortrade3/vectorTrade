# VectorTrade UI/UX Design System & Architecture Guide
**Version:** 2.0 (Master Dark Minimalist + Matte Claymorphism)  
**Scope:** VectorTrade Offline (`offline/templates/*`) and VectorTrade Online (`online/templates/*`)  
**Generated via:** Hermes Agent UX Research & VectorTrade Frontend Audit

---

## 1. Visual Philosophy & Core Aesthetic

VectorTrade blends **Colored Minimalism**, **Flat Structural Layout**, and subtle **Matte Claymorphism (Soft UI Evolution)**:
- **Dark-Only & Glare-Free:** Pure `#000000` black + `#FFFFFF` white causes retinal halation during long sessions. All surfaces use calibrated slate-navy depths (`#0A0D14`, `#121722`, `#19202E`).
- **Tactile Matte Depth (No Glassmorphism Blobs):** Cards use a crisp 1px hairline border plus a subtle top inner light edge (`inset 0 1px 0 rgba(255,255,255,0.05)`) and shallow ground shadow — zero backdrop blur blobs, zero neon glows.
- **Anti-AI-Slop Enforcement:**
  1. **No purple/indigo/violet gradients** — primary brand accent is **Precision Cobalt (`#2563EB`)**.
  2. **No gradient text, floating hype pills above headlines, or marketing buzzwords** ("Quantum", "Hyper-Scale", "Coming Soon").
  3. **No `Inter` font** — uses **Plus Jakarta Sans** for UI + **JetBrains Mono** (`tabular-nums`) for all numbers, tickers, prices, quantities, and timestamps.
  4. **No bouncing or spring overshoot animations** (`animate-bounce`, `animate-pulse`, `scale-105`, `apple-spring`) — only crisp `150ms ease-out` `background-color` / `border-color` transitions.
  5. **No tiny `10px uppercase` all-caps labels** — use readable `12px` sentence/title case labels in `#94A3B8` / `#64748B`.
  6. **No icon box inside every card** and **no `rounded-full` everywhere** — cards use `10px–12px` radii, buttons use `8px`, inline status badges use `6px`, and `rounded-full` is reserved strictly for tiny `6px` status dots.
  7. **1 Primary CTA per screen** in Precision Cobalt (`#2563EB`); secondary actions use matte tactile controls (`#19202E`).
  8. **Left-aligned reading hierarchy** across all dashboards (except the centered `/login` card).
  9. **Real live/synced data only** — zero hardcoded fake ledger stories (`TVSMOTOR`, `₹5,00,000`, `INFY -66`).

---

## 2. Master Dark Color Tokens

```css
:root {
  /* Surfaces */
  --surface-canvas:        #0A0D14; /* App background canvas */
  --surface-well:          #07090E; /* Recessed search wells, table headers */
  --surface-card:          #121722; /* Matte clay data card */
  --surface-control:       #19202E; /* Tactile buttons, segmented control containers */
  --surface-control-hover: #222B3D; /* Hover state */
  --surface-active:        #2A354B; /* Active control fill */

  /* Hairline Borders */
  --border-subtle:         rgba(255, 255, 255, 0.07);
  --border-strong:         rgba(255, 255, 255, 0.12);
  --border-highlight:      rgba(255, 255, 255, 0.05);

  /* Text Hierarchy (WCAG AA+) */
  --text-primary:          #F1F5F9; /* Primary headings, key prices (13.8:1) */
  --text-secondary:        #94A3B8; /* Descriptions, table text (6.7:1) */
  --text-muted:            #64748B; /* Labels, table headers, timestamps (4.5:1) */

  /* Precision Cobalt (Primary Brand) */
  --brand-primary:         #2563EB;
  --brand-hover:           #1D4ED8;
  --brand-surface:         #0E1B38;
  --brand-border:          #1D4ED8;

  /* Semantic Status (Glare-Free) */
  --profit-primary:        #10B981;
  --profit-surface:        #06231A;
  --profit-border:         #0B5E43;

  --loss-primary:          #EF4444;
  --loss-surface:          #280F12;
  --loss-border:           #7F1D1D;

  --warning-primary:       #F59E0B;
  --warning-surface:       #261905;
  --warning-border:        #78350F;

  --info-primary:          #38BDF8;
  --info-surface:          #0C2133;
  --info-border:           #0369A1;
}
```

---

## 3. Typography & 4-Point Spatial Grid

- **Fonts:** `Plus Jakarta Sans` (UI copy, navigation, section headings) + `JetBrains Mono` with `font-variant-numeric: tabular-nums` (every number, rupee balance, percentage, quantity, timestamp, ticker).
- **Spacing Scale:** Strict multiples of 4px (`4px`, `8px`, `12px`, `16px`, `24px`, `32px`).
- **Currency Formatting:** Put `(₹)` in table headers (`Entry (₹)`, `P&L (₹)`) when appropriate, keep top-level KPIs crisp with `₹1,00,000.00`, and render blank/unavailable exit cells as `—`.

| Role | Font | Size / Line-Height | Weight |
| :--- | :--- | :--- | :--- |
| Display Page Title | Plus Jakarta Sans | `24px / 32px` | 700 |
| Section Header | Plus Jakarta Sans | `16px / 24px` | 600 |
| Card Title | Plus Jakarta Sans | `14px / 20px` | 600 |
| Body Copy | Plus Jakarta Sans | `13px / 20px` | 400 |
| UI Label / Th | Plus Jakarta Sans | `12px / 16px` | 500 |
| Big KPI Value | JetBrains Mono (`tabular-nums`) | `20px / 28px` | 600 |
| Table Numeric Cell | JetBrains Mono (`tabular-nums`) | `13px / 18px` | 500 |

---

## 4. Claymorphism + Minimalist CSS Utility Classes

```css
.vt-card {
  background-color: #121722;
  border: 1px solid rgba(255, 255, 255, 0.07);
  border-radius: 10px;
  box-shadow: 0 2px 6px rgba(0, 0, 0, 0.35), inset 0 1px 0 0 rgba(255, 255, 255, 0.05);
}

.vt-control {
  background-color: #19202E;
  border: 1px solid rgba(255, 255, 255, 0.11);
  border-radius: 8px;
  color: #F1F5F9;
  box-shadow: 0 1px 2px rgba(0, 0, 0, 0.35), inset 0 1px 0 0 rgba(255, 255, 255, 0.07), inset 0 -1px 0 0 rgba(0, 0, 0, 0.3);
  transition: background-color 150ms ease-out, border-color 150ms ease-out;
}
.vt-control:hover {
  background-color: #222B3D;
  border-color: rgba(255, 255, 255, 0.18);
}

.vt-btn-primary {
  background-color: #2563EB;
  border: 1px solid #3B82F6;
  border-radius: 8px;
  color: #FFFFFF;
  font-weight: 600;
  box-shadow: 0 2px 4px rgba(0, 0, 0, 0.35), inset 0 1px 0 0 rgba(255, 255, 255, 0.18);
  transition: background-color 150ms ease-out, border-color 150ms ease-out;
}
.vt-btn-primary:hover {
  background-color: #1D4ED8;
}

.vt-well {
  background-color: #07090E;
  border: 1px solid rgba(255, 255, 255, 0.07);
  border-radius: 8px;
  box-shadow: inset 0 1px 3px rgba(0, 0, 0, 0.5);
}
```

---

## 5. Standardized 56px Global Navbar Spec (Zero Overflow, Single Line)

Every navbar in both apps uses:
- Fixed height `h-14` (`56px`), `sticky top-0 z-40 bg-[#0A0D14]/95 border-b border-white/[0.08]`.
- Container: `max-w-[1400px] mx-auto px-6 h-full flex items-center justify-between gap-4`.
- All nav links enforce `whitespace-nowrap` and `rounded-lg` (`8px`). No link wraps onto 2+ lines at `1440px`.

### Offline App Navbar (`offline/templates/*`)
- Left: `VectorTrade` + muted `OFFLINE` tag (`#19202E`).
- Links (`<= 4` top items):
  1. `Dashboard` (`/`)
  2. `Orders` (`/orders`)
  3. `Strategies` (`/strategies`)
- Right: Compact status indicator (`Ready` dot `#10B981`) + Task Logs toggle (when on `/`).
- *(Note: The 6 execution pipeline steps live inside a horizontal segmented Stage Bar on the Dashboard body instead of overflowing the top navbar.)*

### Online App Navbar (`online/templates/*`)
- Left: `VectorTrade` + muted `CLOUD` tag (`#19202E`).
- Links (exact same 5 links on every page):
  1. `Home` (`/`)
  2. `Orders` (`/orders`)
  3. `Execution Plan` (`/plan`)
  4. `MegaBull` (`/megabull`)
  5. `Strategies` (`/strategies`)
- Right: Compact `Atlas: <ms>` + `root` + `Sign Out` icon/text — `whitespace-nowrap`, never overflows 1440px.
- *(Note: `Square Off All` is removed from the global navbar and lives inside MegaBull's dedicated Risk Controls toolbar with confirmation safeguard.)*

---

## 6. Page-by-Page Redesign Blueprint

### Offline App Pages
1. **`/` (`offline/templates/index.html`)**:
   - Reduce 11-link wrapped top navbar to 3 clean top routes (`Dashboard`, `Orders`, `Strategies`) + inline `50MA Trades` & `Task Logs` quick views in a compact secondary bar + a **6-Stage Horizontal Pipeline Strip** (`Download` → `Features` → `Clean` → `Train` → `Inference` → `Analysis`) directly in the page body.
   - Replace 294 purple tokens, gradients, `apple-spring` bounces, and floating hype pills with matte `#121722` cards and 1 Cobalt CTA (`Run Daily Analysis`).
2. **`/orders` (`offline/templates/orders.html`)**:
   - Fix `ONLINE CLOUD` badge to `OFFLINE`; remove broken `/megabull` link; slim header telemetry so nothing wraps or clips the table.
3. **`/strategies` & `/pairs` (`offline/templates/strategies.html`, `offline/templates/pairs.html`)**:
   - Swap all purple accents for Precision Cobalt `#2563EB` and Emerald `#10B981`; use clean `#121722` pair cards and dark Chart.js grids.

### Online App Pages
1. **`/login` (`online/templates/login.html`)**:
   - Clean centered `#121722` card (`380px`), no ambient radial blur blob, Cobalt Sign In CTA, plain access footer.
2. **`/` (`online/templates/coming_soon.html` & `online/templates/overview.html`)**:
   - Remove "Coming Soon" and "VectorTrade Quantum" hype; include all 5 top nav links (adding `Strategies`); left-aligned 4 KPI cards (`₹1,00,000.00` capital, Armed Setups, MegaBull Status, 3 Strategies) + 4 clean navigation gateway cards.
3. **`/orders` (`online/templates/orders.html`)**:
   - `max-w-[1400px]` layout with zero horizontal overflow at `1440px`, single-line navbar, `Square Off All` moved to Risk Controls, clean 3-tab switcher (`Confirmed Orders`, `All Orders`, `Trade Book`), all 10 table columns fitting inside viewport.
4. **`/plan` (`online/templates/plan.html`)**:
   - Single-line nav (`Execution Plan` + inline count), 5-card KPI row, interactive capital presets (`₹50k`, `₹100k`, `₹200k`), and a **6-column responsive grid** (`grid-cols-6`) for the Filter Workflow Map so `#5 Alphabetical` and `#6 Final List` are never clipped on the right.
5. **`/megabull` & `/megabull/report` (`online/templates/megabull.html`, `online/templates/megabull_report.html`)**:
   - Zero header overflow; Risk Controls toolbar (`Place Order`, `Sync Brackets`, `Square Off All` with confirm modal) placed cleanly above holdings table; remove hardcoded `TVSMOTOR` / `INFY (-66 qty)` / `₹5,00,000` / `+₹1,800.02` text so live broker/ledger values reflect the real clean state.
6. **`/strategies` (`online/templates/strategies.html`)**:
   - Identical Master Dark Cobalt + Matte Clay aesthetic matching Offline `/strategies`, synced across all 5 top nav links.
