# Estimating claim costs for French motor insurance

On 101,702 held-out policies, the insurer paid **€7.43 million** in claims. A frequency–severity model predicted €9.36 million. XGBoost came closer at €8.39 million, but still overshot the total by nearly €1 million.

I kept the frequency–severity GLM as the pricing benchmark. XGBoost improved the aggregate estimate, yet its validation deviance was only 0.14% lower. Before using either model to set premiums, I would check whether the gap between predicted and paid losses persists in a later policy year.

[Pricing note](reports/pricing_note.pdf) · [Model specification](docs/decisions.md) · [Reproduction guide](docs/reproduction.md)

## How the models compare

Pure premium is expected claim cost per vehicle-year, before expenses, profit and taxes. The test portfolio recorded €137.77 per vehicle-year, compared with €176.56 in training. That difference matters when interpreting the scores.

| Model | Validation deviance | Test deviance | Predicted cost per vehicle-year on test | Test observed / predicted |
| --- | ---: | ---: | ---: | ---: |
| Training average | 131.35 | 117.16 | €176.56 | 0.7803 |
| Poisson × Gamma GLM | 126.12 | 111.66 | €173.62 | 0.7935 |
| Tweedie XGBoost | 125.94 | 111.14 | €155.64 | 0.8852 |

Lower deviance indicates a better fit. A ratio below one means the model predicted more than the portfolio paid. The [score table](reports/model_scores_combined.csv) includes both versions of each model.

## Where the models disagree

![Observed costs and model estimates across ten groups ranked by the ratio of XGBoost to GLM predictions](reports/model_comparison.png)

Each group contains about 5,393 vehicle-years of exposure. At the left, XGBoost was closer to the observed cost of €219.44. At the right, XGBoost predicted €288.01 against €194.74 observed, and the GLM was closer. The two models disagree most at the ends, but neither consistently gets both ends right.

## Why the claim count matters

The [policy file](https://www.openml.org/d/41214) and [payment file](https://www.openml.org/d/41215) disagree on claim counts for 9,117 policies. To keep the frequency and severity calculations consistent, I counted positive payment records and used the reported claim count as an audit check.

Aggregating payments before the SQL join kept each policy's exposure in the denominator once. The resulting book contains 678,013 policies, 358,499 vehicle-years and 26,444 paid claims.

[Data audit](reports/audit.csv) · [Vehicle-age analysis](reports/vehicle_age.png) · [Segment totals](reports/segment_summary.csv) · [Power BI measures](reports/powerbi_dax.txt)
