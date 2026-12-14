# IMC Prosperity 4 · Research reflections

[All rounds](README.md) · [Options](round3/ROUND3_DESCRIPTION.md) · [Microstructure](round4/ROUND4_DESCRIPTION.md) · [Pairs](round5/ROUND5_DESCRIPTION.md)

## Key Research Themes

**Bridging theory and market friction.**
The core tension throughout this competition was reconciling mathematically rigorous frameworks — SABR, Orc-Wing, OU processes — with the realities of a simulated limit order book: spread costs, toxic order flow, and regime shifts that don't announce themselves. That gap is where most of the alpha was lost, and where most of the learning happened.

**Diagnosing overfitting in real time.**
Rounds 3 and 5 both involved strategies that looked strong in-sample and failed out-of-sample. Documenting the precise moment each broke down — and why — is the central purpose of this archive.

---

## Post-Mortem: Where I Got It Wrong

### Round 3–4 · The Cost of Delayed Structural Insight

In Round 3, I committed significant effort to fitting the **Orc-Wing model** to the implied volatility surface and building a **gamma scalping** strategy around it. The IV surface was persistently upward-sloping as TTM decreased — a structural signal I noted but didn't immediately decode.

It wasn't until Round 4 that I identified the mechanism: **volatility clustering**, visible through log-moneyness, was driving the short-dated IV premium. By then, the window for capturing that alpha in the options space had already closed.

**What changed:** I now treat IV surface shape as a first-pass diagnostic before committing to any model family. Structural signals don't wait for theoretical confirmation.

---

### Round 5 · Anchoring Bias and the Overfitting Trap

The final round involved pairs trading. The competition organizers hinted at a **lead-lag relationship** between assets — and that hint became the problem.

I spent the majority of my available research time attempting to capture this lag through cross-correlation modeling. Nothing produced a robust out-of-sample signal. Under time pressure, the team fell back on an ad-hoc Z-score combination that fit the in-sample P&L curve with no cointegration testing to back it.

When the strategy hit the live environment, it collapsed. The drawdown affected both P&L and final standings.

**What changed:** The failure reframed how I approach competition hints entirely. An organizer nudge is a hypothesis, not a fact — it still needs to survive rigorous OOS validation before deployment. Anchoring on the hint cost us the statistical discipline that should have been non-negotiable.

---

## Concluding Framework

This competition reinforced a single principle I now treat as foundational:

> *A model that works beautifully in-sample will decay out-of-sample the moment statistical discipline is traded for a quick fix.*

The Round 5 failure in particular shifted my research philosophy — from chasing alpha signals toward building **regime-adaptive risk guardrails** that hold even when the market structure stops cooperating.

The scars are in the writeups. The framework they produced is what this archive is really about.
