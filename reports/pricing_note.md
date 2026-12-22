# Motor Pure Premium - Pricing Recommendation
Generated: 2026-12-22
Selected model: v1 frequency-severity GLM; v2 rejected.

## Executive summary
Both models improve over baseline; GLM captures most gain;
XGBoost adds only marginal gain and unstable extreme calibration;
v2 failed validation and was rejected.
Retain GLM as credible baseline; not a filed or approved price change.

## Validation scores
```text
model           obs/pred    deviance
baseline          0.8631    131.3476
glm               0.8682    126.1176
xgboost           0.9762    125.9431
```

## Test scores
```text
model           obs/pred    deviance
baseline          0.7803    117.1614
glm               0.7935    111.6610
xgboost           0.8852    111.1393
```

## Audit
```text
metric                                     value
freq_rows                                678,013
sev_rows                                  26,639
duplicate_idpol_in_freq                        0
unmatched_freq_policies                  653,069
severity_ids_not_in_freq                       6
nonpositive_claim_amount                       0
claimnb_mismatch_policies                  9,117
policy_rows                              678,013
nonpositive_exposure                           0
exposure_gt_one                            1,224
```

## Split summary
```text
split   policies    exposure   claims           loss      rate
train    474,609   250,907.8   18,570   44,301,485.5    176.56
valid    101,702    53,663.2    3,910    8,177,965.7    152.39
test     101,702    53,928.5    3,964    7,429,765.3    137.77
```

## Double-lift (v1)
```text
dec   exposure  claims         loss  observed  glm_rate  xgb_rate
  1    5,392.7     538  1,183,375.2    219.44    392.49    177.51
  2    5,392.6     368    612,916.9    113.66    216.16    143.00
  3    5,392.9     377    584,718.4    108.42    189.88    145.45
  4    5,392.9     412    742,581.4    137.70    179.05    158.48
  5    5,392.7     275    412,416.6     76.48    117.41    115.84
  6    5,392.5     345    686,051.1    127.22    115.08    116.74
  7    5,393.0     365    617,832.4    114.56    123.10    126.36
  8    5,392.6     419    892,398.9    165.48    140.38    148.44
  9    5,393.4     319    647,237.5    120.01    117.75    136.56
 10    5,393.1     546  1,050,236.9    194.74    144.95    288.01
```

## Calibration by age (v1)
```text
age_band   exposure         loss  observed  glm_rate  xgb_rate
11-20      15,484.2  2,164,231.0    139.77    185.19    172.23
6-10       14,739.8  1,943,270.0    131.84    178.02    152.83
2-5        15,409.7  2,148,358.9    139.42    161.55    148.40
0-1         7,490.5  1,137,258.3    151.83    167.05    148.70
20+           804.3     36,647.1     45.56    163.17     90.93
```

## Appendix A - v2 rejected
```text
depth rounds  model           obs/pred    deviance
    3    100  xgb_d3_r100       1.0913    132.1761
    5    100  xgb_d5_r100       1.1814    137.7111
    3    300  xgb_d3_r300       1.1447    137.1818
    5    300  xgb_d5_r300       1.2899    146.0051
```

### v2 validation
```text
model           obs/pred    deviance
baseline_v2       0.8631    131.3476
glm_v2            0.8714    132.4953
xgboost_v2        1.0913    132.1761
```

### v2 test
```text
model           obs/pred    deviance
baseline_v2       0.7803    117.1614
glm_v2            0.7975    108.3285
xgboost_v2        0.9897    110.6587
```

## Limitations
- Random split does not establish future stability.
- Test observed rate lower than train baseline; models overpredict.
- Sparse 20+ age band; audit mismatches in decisions.md.