# IMC Prosperity 4 · Research journal

**Y-FoRM · 2026** &nbsp; / &nbsp; Individual research &nbsp; / &nbsp; Team peak through Round 4 · **#200 worldwide** · **#1 in South Korea**

In Round 1, I had to decide where to quote two products. One gained about 1,000 points a day. The other stayed near 10,000 until it started falling in the competition. By Round 5 I was asking the same question across 50 products. **When does a pattern justify a trade?**

[![Round 1 mid-prices. Pepper root climbs from 10,000 to 13,000 while osmium fluctuates near 10,000.](round1/_img/mid-prices.svg)](round1/ROUND1_DESCRIPTION.md)

*Round 1 sample. Each point averages positive mid-prices over 100 observations per product. The panels use separate price scales.* [Source CSVs](round1/_source_data/)

## Five experiments

Open a **round** for the argument or **analysis** for the code and saved charts. Rounds 1 and 2 were qualifiers.

| Round | What I learned | Evidence |
| :--- | :--- | :--- |
| [**01 · Market making**](round1/ROUND1_DESCRIPTION.md) | A linear trend fit pepper. When osmium drifted down, my quotes kept buying into the decline. | [Analysis](round1/_source_code/RESEARCH_CODE.md) · [Data](round1/_source_data/) |
| [**02 · Auction design**](round2/ROUND2_DESCRIPTION.md) | My access bid cleared. In the manual game, my Beta model missed the roughly 450 teams that spent nothing on Speed. | [Analysis](round2/_source_code/RESEARCH_CODE.md) · [Data](round2/_source_data/) |
| [**03 · Options pricing**](round3/ROUND3_DESCRIPTION.md) | A 5–10 tick signal at the midpoint faced spreads above 30 ticks. I switched to passive quotes. | [Analysis](round3/_source_code/RESEARCH_CODE.md) · [Data](round3/_source_data/) |
| [**04 · Order flow**](round4/ROUND4_DESCRIPTION.md) | Log-moneyness reverted slowly. In backtests, the 15th and 85th percentiles gave better entries than the fitted OU bands. | [Analysis](round4/_source_code/RESEARCH_CODE.md) · [Data](round4/_source_data/) |
| [**05 · Pairs trading**](round5/ROUND5_DESCRIPTION.md) | I took a one-day lead–lag pattern into the final round without testing it on the next two days. The strategy lost money. | [Analysis](round5/_source_code/RESEARCH_CODE.md) · [Data](round5/_source_data/) |

## Two decisions I would revisit

### How much was the options signal worth after execution?

I spent Round 3 fitting an Orc-Wing volatility curve. A simpler calculation would have changed the order of my work. Could I capture the difference between the model price and the midpoint at the bid or ask? In Round 4, studying how log-moneyness moved over time gave me a way to test entry thresholds directly.

[Spread costs](round3/ROUND3_DESCRIPTION.md#2-arbitrage-screening) · [Orc-Wing fit](round3/_source_code/RESEARCH_CODE.md#part-26) · [Threshold comparison](round4/ROUND4_DESCRIPTION.md#ou-process-validation)

### What would have made me reject the trade?

On Day 2, a buy imbalance in POLYESTER preceded a small rise in NYLON. I let the competition hint about lead–lag effects influence how I read that chart. I should have frozen the rule, priced entry at the ask and exit at the bid, then tested Days 3 and 4 separately. The portfolio also had overlapping baskets that could accumulate the same exposure.

[Day 2 chart](round5/_source_code/_analysis_img/round5_annotated_48_0.png) · [Missing tests](round5/ROUND5_DESCRIPTION.md#the-critical-failure-point) · [Five implementation mistakes](round5/ROUND5_DESCRIPTION.md#production-post-mortem-what-the-code-got-wrong)

[Read the original research reflections](REFLECTIONS.md)

## Open a notebook

The analysis pages above work on GitHub without running Python. For interactive Plotly figures, open a notebook in a fresh Colab runtime.

[Round 1 ↗](https://colab.research.google.com/github/donghanko/IMC-Prosperity-4-Personal/blob/main/round1/_source_code/research_code.ipynb) · [Round 2 ↗](https://colab.research.google.com/github/donghanko/IMC-Prosperity-4-Personal/blob/main/round2/_source_code/research_code.ipynb) · [Round 3 ↗](https://colab.research.google.com/github/donghanko/IMC-Prosperity-4-Personal/blob/main/round3/_source_code/research_code.ipynb) · [Round 4 ↗](https://colab.research.google.com/github/donghanko/IMC-Prosperity-4-Personal/blob/main/round4/_source_code/research_code.ipynb) · [Round 5 ↗](https://colab.research.google.com/github/donghanko/IMC-Prosperity-4-Personal/blob/main/round5/_source_code/research_code.ipynb)

<details>
<summary>Run locally or rebuild the analysis pages</summary>

From the repository root, use a Python 3.11 environment and start JupyterLab.

```sh
python -m pip install jupyterlab numpy pandas scipy matplotlib plotly
python -m jupyterlab
```

Open `roundN/_source_code/research_code.ipynb` for the round you want. Start the kernel in `_source_code` so that `../_source_data` points to the matching CSVs. The notebooks preserve the original exploratory work and saved outputs. Results from stochastic cells can vary.

To refresh the Markdown pages from saved notebook outputs, run `python tools/export_research.py`. To check them without writing, run `python tools/export_research.py --check`. The exporter uses the Python standard library and matches each embedded PNG to its file in `_analysis_img`.

</details>

---

This archive covers my own experiments, derivations and simulations. Team submissions and shared production code are outside its scope. The ranking above is a peak through Round 4.
