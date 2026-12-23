# Motor liability pricing review

Paid losses totaled €7.43m across 101,702 test policies. The GLM overestimated losses by €1.93m. XGBoost reduced that gap to €0.96m.

XGBoost lowered validation deviance by 0.14% relative to the GLM. I kept the GLM as the benchmark because its frequency and severity components can be reviewed separately. Both estimates need a check against a later policy year.

3,964 paid claims  /  53,928.5 vehicle-years  /  €137.77 paid per vehicle-year

| Model | Validation dev. | Test dev. | Predicted loss | Paid / predicted |
| --- | ---: | ---: | ---: | ---: |
| Training average | 131.35 | 117.16 | €9.52m | 0.7803 |
| GLM | 126.12 | 111.66 | €9.36m | 0.7935 |
| XGBoost | 125.94 | 111.14 | €8.39m | 0.8852 |

Lower deviance is better. A ratio below one indicates overprediction.

## Where the estimates diverge

![Loss per vehicle-year by prediction ratio](model_comparison.png)

In group 1, XGBoost estimated €177.51 against €219.44 paid per vehicle-year. The GLM estimated €392.49. In group 10, the GLM was closer at €144.95 against €194.74 paid. XGBoost estimated €288.01.

For vehicles aged 0–1, XGBoost estimated €148.70, just below the observed €151.83. For vehicles over 20, both estimates exceeded the observed €45.56. Only 30 paid claims supported that last estimate.

## Additional predictors

Adding age bands, region and population density raised validation deviance to 132.50 for the GLM and 132.18 for XGBoost. Both scores were worse than the constant benchmark. I retained the original specification.

Source data from OpenML datasets 41214 and 41215. All comparisons use paid claim costs before expenses.
