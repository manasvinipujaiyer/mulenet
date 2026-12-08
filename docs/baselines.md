# Published baselines on HI-Small

Paper: Altman, Blanuša, von Niederhäusern, Egressy, Anghel and Atasu,
"Realistic Synthetic Financial Transactions for Anti-Money Laundering Models",
NeurIPS 2023, Datasets and Benchmarks Track
([arXiv:2306.16424](https://arxiv.org/abs/2306.16424)).

All scores are minority-class (laundering) F1 in percent, copied as printed.
GFP means graph features from the paper's Graph Feature Preprocessor.

## Official comparison: NeurIPS 2023 proceedings, Table 2

Source:
[proceedings PDF](https://proceedings.neurips.cc/paper_files/paper/2023/file/5f38404edff6f3f642d6fa5892479c42-Paper-Datasets_and_Benchmarks.pdf).
Caption: "Minority class F1 scores (%). HI indicates a higher illicit ratio. LI
indicates a lower ratio."

| Model | HI-Small F1 (%) |
|---|---|
| GIN | 28.70 ± 1.13 |
| GIN + EU | 47.73 ± 7.86 |
| PNA | 56.77 ± 2.41 |
| GFP + LightGBM | 62.86 ± 0.25 |
| GFP + XGBoost | 63.23 ± 0.17 |

These match Table 2 of [arXiv v3](https://arxiv.org/abs/2306.16424v3)
(25 January 2024), the latest arXiv version when checked on 30 November 2026.

## Historical: arXiv v1, Table 2

Source: [arXiv v1](https://arxiv.org/abs/2306.16424v1) (22 June 2023), Table 2,
with the same caption. These figures are superseded and are not MuleNet's
comparison.

| Model | HI-Small F1 (%) |
|---|---|
| MLP | 24.11 ± 1.47 |
| GIN | 39.31 ± 4.86 |
| GAT | 36.17 ± 7.74 |
| PNA | 51.87 ± 4.25 |
| GIN + EU | 59.21 ± 4.61 |

v1 has no GFP + LightGBM or GFP + XGBoost rows.

## How these numbers were read

Table 2's HI-Small figures were read from the proceedings PDF twice by an AI tool
(30 November and 8 December 2026) and cross-checked against arXiv v3; nobody has
checked them by hand. The paper does not define the ±. Appendix C mentions
training four models with different random seeds for the gradient-boosting
results, so the ± likely reflects variation across seeds, but whether it is a
standard deviation is not stated.

The v1 figures were also read from the PDF by an AI tool and not checked by hand.
arXiv v2 was not checked.

## No results by laundering pattern

The paper reports results by model and dataset, not by laundering pattern. In the
proceedings version, no results table breaks model scores down by pattern.
Tables 6–8 describe patterns in LI-Large (counts and rates) without any model
performance.

## Recorded for v2, not used in v1

These are published figures only. v1 never loads LI-Small data.

Proceedings Table 2, LI-Small:

| Model | LI-Small F1 (%) |
|---|---|
| GIN | 7.90 ± 2.78 |
| GIN + EU | 20.62 ± 2.41 |
| PNA | 16.45 ± 1.46 |
| GFP + LightGBM | 20.83 ± 1.50 |
| GFP + XGBoost | 27.30 ± 0.33 |

Table 3 ("Minority class F1 scores (%) of models trained on HI datasets and
evaluated on LI datasets") shows GFP + LightGBM at 0.02 ± 0.03 on LI-Small: for
that model, training on HI did not transfer to LI.
