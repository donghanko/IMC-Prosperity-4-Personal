# Round 5: Pairs Trading — Post-Mortem

[All rounds](../README.md) · [Analysis](_source_code/RESEARCH_CODE.md) · [Notebook](_source_code/research_code.ipynb) · [Colab](https://colab.research.google.com/github/donghanko/IMC-Prosperity-4-Personal/blob/main/round5/_source_code/research_code.ipynb) · [CSV data](_source_data/)

[Screening the universe](#phase-1-universe-screening) · [Testing pairs within a sector](#phase-3-intra-sector-obi-lead-lag) · [How the Day 2 signal slipped through](#the-critical-failure-point) · [Key takeaways](#key-takeaways)

> **Theme:** Pairs trading across a 50-product universe spanning 10 sector groups
>> **Outcome:** Strategy collapsed in live environment. The most instructive round of the competition.

---

## Overview

Round 5 introduced the largest and most complex asset universe of the competition — 50 products across 10 sector groups (GALAXY_SOUNDS, MICROCHIP, SNACKPACK, SLEEP_POD, TRANSLATOR, and others). The organizers hinted at a **lead-lag relationship** between assets as the key to alpha generation.

That hint became the problem.

This document is not a strategy writeup. It is a forensic account of how a weak in-sample signal — never validated out-of-sample — made it into live deployment, and what the failure cost.

[Follow the exploratory analysis](_source_code/RESEARCH_CODE.md#part-36) or [inspect the 40-tick bid and ask chart](_source_code/_analysis_img/round5_annotated_48_0.png).

---

## The Search Process

### Phase 1: Universe Screening

The first pass covered the full product universe: spread distributions, OBI (Order Book Imbalance) statistics, return correlation matrices, and cross-group correlation structure.

**What the data showed:**
- Intra-group correlations were high and positive — products within the same sector moved together
- Cross-group correlations were close to zero — no obvious cross-sector pair candidates
- OBI had weak forward predictive power across most products — correlations between OBI at time *t* and returns at *t+1* were small and inconsistent across days

This ruled out most obvious pair structures early. The search narrowed to intra-sector lead-lag.

### Phase 2: Sector-Level Lead-Lag

Sector indices (price sums per group) were visualized day by day to test whether any sector consistently moved before another.

**Finding:** No consistent cross-sector timing pattern. Sector indices moved roughly contemporaneously. The aggregation likely masked intra-sector structure, but no sector-level signal survived.

### Phase 3: Intra-Sector OBI Lead-Lag

The main research effort. For each sector, OBI spikes in one product were used as signals, and the forward price response of other products in the same sector was measured over 1–40 tick horizons.

Sectors tested: **SNACKPACK**, **TRANSLATOR**, **SLEEP_POD**.

| Sector | Pair Tested | Finding |
|--------|------------|---------|
| SNACKPACK | VANI/RASP/STRAW OBI → CHOCO price | Signal smaller than spread cost. Negative net edge. |
| SNACKPACK | VANI/RASP/STRAW OBI → PISTACHIO price | Weak correlation at short lags, no persistence. |
| SNACKPACK | PCA min-vol basket | Variance reduced, no mean-reverting residual. |
| TRANSLATOR | SPACE_GRAY/CHARCOAL/VOID OBI → GRAPHITE price | OBI near zero, forward curves flat. Noise. |
| SLEEP_POD | POLYESTER OBI → NYLON price | Weak directional response at 1–10 ticks on Day 2. |
| SLEEP_POD | NYLON OBI → POLYESTER price | No consistent response. |

---

## The Critical Failure Point

SLEEP_POD POLYESTER → NYLON was the only candidate that showed any directional structure. On Day 2, buy signals (OBI ≥ 0.5 on POLYESTER) produced a slight positive forward return in NYLON over 5–10 ticks.

This is where the process broke down.

**What should have happened:**
1. Validate the signal on Day 3 and Day 4 before treating it as real
2. Test whether the edge survived actual transaction costs (entry at ask, exit at bid)
3. Run cointegration testing on the POLYESTER/NYLON spread before constructing a Z-score

**What actually happened:**
The organizer's lead-lag hint made the Day 2 observation feel like confirmation rather than a hypothesis. Under time pressure, the team combined this weak signal with ad-hoc Z-score pair construction — no cointegration test, no OOS validation — and deployed it.

The extended lag analysis (40 ticks, decomposed by actual entry prices) made the problem clear in hindsight: even at 40 ticks, the profit zone between entry price and future bid/ask was minimal to negative. The signal that appeared directional at mid-price on Day 2 did not survive spread costs, and it did not generalize to other days.

**In the live environment, the strategy collapsed.** P&L and final standings both took the hit.

---

## Forensic Diagnosis

**Why did a Day 2 signal make it to deployment?**

Three compounding failures:

**1. Anchoring bias.** The organizer's hint created a prior that a lead-lag signal *existed*. Every weak pattern that fit the narrative felt like evidence. Every pattern that didn't fit was set aside. The prior should have been skeptical by default — "show me this survives OOS" — not confirmatory.

**2. Time pressure collapsed the validation standard.** Rigorous OOS testing takes time. Under competition pressure, the implicit threshold for "good enough to deploy" dropped from "statistically robust" to "looked right on the chart." These are not the same thing.

**3. Z-score without cointegration is curve fitting.** Constructing a Z-score spread between two assets assumes the spread is stationary. That assumption needs to be tested — Engle-Granger, Johansen, or at minimum an ADF test on the spread series. None of this was done. The strategy was built on an assumption that was never verified.

---
## Production Post-Mortem: What the Code Got Wrong

The forensic diagnosis above covers the research process failures. This section covers
the execution-layer failures — problems embedded in the deployed strategy itself,
independent of whether the underlying signals were valid.

### 1. Asset Collision Across Baskets

The same asset appeared in multiple baskets simultaneously. `asset_targets` accumulated
position requests from every basket, meaning a single asset could receive conflicting or
amplifying signals from several strategies at once. When multiple baskets agreed on
direction — which happened often, given overlapping asset universes — gross exposure
spiked well beyond what any single basket's position limit implied. The per-asset LIMIT
clip was the only guardrail, and it was too coarse to prevent directional crowding.

What was needed: explicit asset-level tracking of which baskets held a position, with
hard limits on how many concurrent baskets could touch the same asset.

### 2. Static Mean and Sigma (In-Sample Lock-In)

Every basket's mean and sigma were hardcoded from in-sample estimation and never updated
during live trading. As the spread distribution shifted — which it does continuously in
a tick-level environment — the z-score calculation drifted away from the true
distributional center. Entry and exit thresholds that looked calibrated in-sample
became increasingly arbitrary out-of-sample.

What was needed: a rolling estimator or Kalman filter to track the spread mean in real
time, treating it as a latent variable rather than a fixed constant.

### 3. Reversion Speed Ignored

All baskets shared the same position limit of 10, regardless of how quickly their
spreads mean-reverted. A basket with a half-life of 500 ticks held positions just as
large and just as long as one with a half-life of 50 ticks — but with far more capital
tied up and far more exposure to directional drift in the interim. Slow-reverting
baskets accumulated positions to their limits and then sat there, not reverting, while
the market moved against them.

What was needed: half-life estimation per basket, with position limits scaled inversely
to half-life. Baskets with half-lives beyond a threshold should have been excluded
entirely — low frequency, high accuracy over low accuracy, high frequency.

### 4. No Stop-Loss on Cointegration Breakdown

The strategy had a `STOP_Z = 3.0` trigger, but this only fired when the z-score itself
was extreme. It did not detect cointegration breakdown — the case where the spread
permanently dislocates rather than mean-reverting. Several cross-sector pairs
(e.g., PANEL ↔ ROBOT, PEBBLES ↔ OXYGEN_SHAKE) lacked any fundamental economic
linkage, making them structurally vulnerable to regime breaks. When those breaks
occurred, the strategy held both legs, expecting reversion that never came, and took
losses on both sides simultaneously.

What was needed: periodic ADF re-testing on live spread data, with automatic position
liquidation if the spread's stationarity could no longer be confirmed.

### 5. Inter-Basket Correlation Ignored

Baskets were designed and validated independently, but they shared overlapping assets
and often responded to the same underlying factors. In practice, a broad market move
caused many baskets to trigger simultaneously in the same direction — creating
unintended directional exposure at the portfolio level that no individual basket's
position limit could contain. The strategy had no mechanism to measure or cap aggregate
factor exposure across baskets.

What was needed: a portfolio-level exposure check before order submission — measuring
net long/short by sector and by common factor, and scaling down or blocking new entries
when aggregate exposure exceeded a neutral threshold.

---
## What This Round Changed

The Round 5 failure reoriented the research philosophy more than any other round.

The specific changes:

**On signal validation:** Any signal that appears on a single day is a hypothesis, not a finding. Minimum bar for deployment is now OOS validation across at least two held-out periods before any live execution.

**On external hints:** Competition organizer nudges are priors, not facts. They narrow the search space — they don't replace the statistical discipline required to validate what you find in that space.

**On pairs construction:** Z-score spread trading requires verified cointegration. Without it, the strategy is in-sample curve fitting with a quantitative-looking wrapper.

**On time pressure:** The moment time pressure starts compressing validation standards, that is the signal to *slow down*, not speed up. A bad strategy deployed is worse than no strategy at all — it actively destroys P&L.

---

## Key Takeaways

- **A Day 2 signal is a hypothesis.** The only question that matters is whether it survives Day 3 and Day 4. If there's no time to check, there's no time to deploy.
- **Anchoring bias is most dangerous when the anchor feels authoritative.** An organizer hint, a confident teammate, a clean-looking chart — any of these can suppress the skepticism that rigorous research requires.
- **Cointegration is not optional in pairs trading.** OBI lead-lag and Z-score construction are both downstream of a stationarity assumption. If the spread isn't stationary, everything built on top of it is fiction.
- **The cost of a bad live strategy exceeds the cost of sitting out.** Deploying an unvalidated strategy doesn't just miss alpha — it generates negative P&L and compounds the damage done by the missed opportunity cost.

---

[← Round 4](../round4/ROUND4_DESCRIPTION.md) · [All rounds](../README.md) · [Round 5 index](README.md)
