suppressPackageStartupMessages({
  library(data.table)
  library(ggplot2)
})

d <- fread("data/processed/test_predictions_v2.csv")
d[, ratio := xgboost / glm]
setorder(d, ratio)
d[, cum_exposure := cumsum(Exposure) / sum(Exposure)]
d[, decile := pmin(10L, pmax(1L, ceiling(cum_exposure * 10)))]

lift <- d[, .(
  exposure = sum(Exposure),
  claims   = sum(paid_n),
  loss     = sum(loss),
  glm_pred = sum(Exposure * glm),
  xgb_pred = sum(Exposure * xgboost)
), by = decile]
lift[, `:=`(
  observed = loss / exposure,
  glm_rate = glm_pred / exposure,
  xgb_rate = xgb_pred / exposure
)]
print(lift)
fwrite(lift, "reports/double_lift_v2.csv")

p <- ggplot(lift, aes(x = factor(decile))) +
  geom_col(aes(y = observed, fill = "Observed"), alpha = 0.4) +
  geom_point(aes(y = glm_rate, colour = "GLM"), size = 2) +
  geom_point(aes(y = xgb_rate, colour = "XGBoost"), size = 2) +
  labs(x = "Decile of XGBoost / GLM (low to high)",
       y = "Loss per vehicle-year",
       title = "Double lift on the test split (v2)") +
  theme_minimal()
ggsave("reports/double_lift_v2.png", p, width = 7, height = 4.5, dpi = 150)

d[, age_band := cut(VehAge, breaks = c(-1, 1, 5, 10, 20, 1000),
                    labels = c("0-1", "2-5", "6-10", "11-20", "20+"))]
cal_age <- d[, .(
  exposure = sum(Exposure),
  loss     = sum(loss),
  glm_pred = sum(Exposure * glm),
  xgb_pred = sum(Exposure * xgboost)
), by = age_band]
cal_age[, `:=`(observed = loss / exposure,
               glm_rate = glm_pred / exposure,
               xgb_rate = xgb_pred / exposure)]
print(cal_age)
fwrite(cal_age, "reports/calibration_by_age_v2.csv")
