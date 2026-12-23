# Model design and selection

## A consistent definition of a claim

The two [OpenML files](sources.csv) contain 678,013 policy records and 26,639 payment records. Policy IDs are unique in the policy file. Six distinct IDs in the payment file have no matching policy. The left join excludes those payments because there is no corresponding exposure.

Reported claim counts sum to 36,102. The matched positive payments total 26,444 records, and the counts differ on 9,117 policies. The files alone do not explain why. For a paid-loss target, the frequency count must refer to the same events that enter the severity denominator. I used positive payment records for both and retained `ClaimNb` for reconciliation.

The [SQL query](../src/02_policy.sql) sums payments by policy before joining. A policy with two payments contributes its exposure once. All 678,013 policies remain, including 653,069 without a payment record. None had nonpositive exposure. I kept the 1,224 exposures above one year at their recorded values.

The [vehicle-age totals](../reports/vehicle_age_summary.csv) give €59,909,216.50 in paid losses over 358,499.45 vehicle-years, or €167.11 per vehicle-year. This is the full portfolio average. The benchmark uses training policies only.

## Specification

I sorted unique policy IDs before shuffling with seed 42. The same split was used throughout. The original run produced the following totals, rounded independently.

| Partition | Policies | Vehicle-years | Paid claims | Paid loss | Loss per vehicle-year |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training | 474,609 | 250,907.8 | 18,570 | €44,301,485.50 | €176.56 |
| Validation | 101,702 | 53,663.2 | 3,910 | €8,177,965.70 | €152.39 |
| Test | 101,702 | 53,928.5 | 3,964 | €7,429,765.30 | €137.77 |

The original GLM and XGBoost specifications both used vehicle age, bonus–malus and area.

- **Frequency.** A Poisson GLM with a log link and log exposure offset estimates the number of paid claims. For an annual prediction, exposure is set to one vehicle-year.
- **Severity.** A Gamma GLM with a log link estimates loss per paid claim on policies with a payment. Weighting by the paid count gives greater weight to averages based on more claims.
- **Pure premium.** Multiplying annual frequency by severity gives a cost per vehicle-year. Multiplying that rate by actual exposure gives predicted policy loss.
- **XGBoost.** The response is loss divided by exposure, with exposure as the weight. The Tweedie power is 1.5, the learning rate is 0.05 and maximum depth is three. The fit allowed up to 500 rounds and stopped after 20 rounds without validation improvement.

## Reading the scores

The [scoring function](../src/03_fit.R) compares each policy's paid loss with its predicted loss over the actual exposure. For paid loss `y` and predicted loss `m`, it sums `4 × (y / √m − 2√y + √m)` over policies and divides by total exposure. The CSV field `weighted_deviance` refers to this calculation on policy totals. Applying exposure weights to annualized rates would give a different statistic at power 1.5.

The calibration ratio divides total paid loss by total predicted loss. For the [double-lift comparison](../reports/double_lift_v1.csv), policies are ranked by XGBoost divided by GLM, then grouped by cumulative exposure. Group 10 represents the highest prediction ratios, which need not be the highest absolute risks.

## Why the GLM remains the benchmark

The GLM reduced validation deviance from 131.35 to 126.12. XGBoost reduced it a further 0.17, to 125.94. Its validation observed-to-predicted ratio of 0.976 was substantially closer to one than the GLM's 0.868. The GLM makes it possible to trace a change in expected cost separately to claim frequency and severity. I retained that benchmark while keeping the better-calibrated challenger for further testing.

The original run reported a best iteration of 86 in the console and 65 in the model attribute. The saved predictions used `iteration_range = c(1, 65)`. The reason for the discrepancy is unresolved. A repeat fit should record the round count and compare predictions before interpreting a difference this small.

## Additional predictors

The second specification replaced numeric vehicle age with bands and added driver age bands, region and log-transformed population density. The best of [four tree configurations](../reports/xgb_grid_validation_v2.csv) used depth three and 100 rounds. Both extended models scored worse on validation than the constant benchmark.

The extended GLM's test deviance of 108.33 was the lowest recorded. Choosing it on that basis would reuse the test set for selection. The original decision stands. A later policy period would provide a fresh comparison.

In the saved vehicle-age tables, the label `20+` covers vehicles **older than 20** because the preceding band includes age 20. The [age chart](../reports/vehicle_age.png) displays this group as 21+.
