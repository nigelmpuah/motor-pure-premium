suppressPackageStartupMessages({
  library(data.table)
  library(xgboost)
  library(Matrix)
})

dir.create("reports", showWarnings = FALSE)
dir.create("model",   showWarnings = FALSE)

policy <- fread("data/processed/policy.csv")

make_features <- function(d) {
  d <- copy(d)
  d[, VehAgeBand := cut(VehAge, breaks = c(-Inf, 1, 5, 10, 20, Inf),
                        labels = c("0-1", "2-5", "6-10", "11-20", "20+"))]
  d[, DrivAgeBand := cut(DrivAge, breaks = c(-Inf, 21, 25, 35, 50, 65, Inf),
                         labels = c("<21", "21-25", "26-35", "36-50", "51-65", "66+"))]
  d[, logDensity := log1p(Density)]
  d
}
policy <- make_features(policy)

tr <- policy[split == "train"]
va <- policy[split == "valid"]
te <- policy[split == "test"]
cat(sprintf("train %d  valid %d  test %d\n", nrow(tr), nrow(va), nrow(te)))

set_levels <- function(train_vec, new_vec) {
  lv <- sort(unique(as.character(train_vec)))
  fb <- names(sort(table(train_vec), decreasing = TRUE))[1]
  out <- factor(as.character(new_vec), levels = lv)
  out[is.na(out)] <- fb
  out
}
factor_cols <- c("Area", "Region", "VehAgeBand", "DrivAgeBand")
for (col in factor_cols) {
  tr[[col]] <- factor(tr[[col]])
  va[[col]] <- set_levels(tr[[col]], va[[col]])
  te[[col]] <- set_levels(tr[[col]], te[[col]])
}

baseline <- sum(tr$loss) / sum(tr$Exposure)
cat(sprintf("baseline pure premium per vehicle-year: %.4f\n", baseline))

## v2 GLM: add driver age bands, region, density, and VehAge bands
f2 <- glm(
  paid_n ~ VehAgeBand + DrivAgeBand + BonusMalus + Area + Region + logDensity +
    offset(log(Exposure)),
  data = tr, family = poisson(link = "log")
)
s2 <- glm(
  I(loss / paid_n) ~ VehAgeBand + DrivAgeBand + BonusMalus + Area + Region + logDensity,
  data = subset(tr, paid_n > 0), weights = paid_n, family = Gamma(link = "log")
)

predict_glm2 <- function(d) {
  unit <- copy(d); unit[, Exposure := 1]
  predict(f2, newdata = unit, type = "response") *
    predict(s2, newdata = unit, type = "response")
}

## v2 XGBoost: matching feature set
form2 <- ~ VehAgeBand + DrivAgeBand + BonusMalus + Area + Region + logDensity
make_X2 <- function(d) sparse.model.matrix(form2, data = d)

Xtr <- make_X2(tr)
Xva <- make_X2(va)
Xte <- make_X2(te)
stopifnot(ncol(Xtr) == ncol(Xva), ncol(Xtr) == ncol(Xte))

dtrain <- xgb.DMatrix(Xtr, label = tr$loss / tr$Exposure, weight = tr$Exposure)
dvalid <- xgb.DMatrix(Xva, label = va$loss / va$Exposure, weight = va$Exposure)
dtest  <- xgb.DMatrix(Xte, label = te$loss / te$Exposure, weight = te$Exposure)

tweedie_dev <- function(y, m) {
  m <- pmax(m, 1e-9)
  4 * (y / sqrt(m) - 2 * sqrt(y) + sqrt(m))
}

score <- function(d, pred_per_unit, label) {
  pred_annual <- pred_per_unit * d$Exposure
  ratio <- sum(d$loss) / sum(pred_annual)
  dev <- sum(tweedie_dev(d$loss, pred_annual)) / sum(d$Exposure)
  data.frame(model = label, obs_pred_ratio = ratio, weighted_deviance = dev)
}

# Rank depth and boosting rounds by validation deviance.
grid <- expand.grid(max_depth = c(3, 5), nrounds = c(100, 300))
grid_res <- list()
for (i in seq_len(nrow(grid))) {
  p <- list(
    objective = "reg:tweedie",
    tweedie_variance_power = 1.5,
    eta = 0.05,
    max_depth = grid$max_depth[i],
    seed = 42,
    nthread = 1
  )
  set.seed(42)
  bst_tmp <- xgb.train(params = p, data = dtrain,
                       nrounds = grid$nrounds[i], verbose = 0)
  pred_va_tmp <- predict(bst_tmp, dvalid)
  sc <- score(va, pred_va_tmp, paste0("xgb_d", grid$max_depth[i], "_r", grid$nrounds[i]))
  grid_res[[i]] <- cbind(
    max_depth = grid$max_depth[i],
    nrounds = grid$nrounds[i],
    sc
  )
}
grid_tbl <- do.call(rbind, grid_res)
print(grid_tbl)
fwrite(grid_tbl, "reports/xgb_grid_validation_v2.csv")

best_row <- grid_tbl[which.min(grid_tbl$weighted_deviance), ]
best_depth <- best_row$max_depth
best_rounds <- best_row$nrounds
cat(sprintf("selected XGBoost: depth=%d rounds=%d (validation dev %.4f)\n",
            best_depth, best_rounds, best_row$weighted_deviance))

params_best <- list(
  objective = "reg:tweedie",
  tweedie_variance_power = 1.5,
  eta = 0.05,
  max_depth = best_depth,
  seed = 42,
  nthread = 1
)
set.seed(42)
bst <- xgb.train(params = params_best, data = dtrain,
                 nrounds = best_rounds, verbose = 0)

## Validation scores
pred_va_glm2 <- predict_glm2(va)
pred_va_xgb2 <- predict(bst, dvalid)
val_scores <- rbind(
  score(va, rep(baseline, nrow(va)), "baseline_v2"),
  score(va, pred_va_glm2, "glm_v2"),
  score(va, pred_va_xgb2, "xgboost_v2")
)
print(val_scores)
cat("\nModel choice frozen before opening test results.\n\n")

# Holdout scores for the selected settings
pred_te_glm2 <- predict_glm2(te)
pred_te_xgb2 <- predict(bst, dtest)
test_scores <- rbind(
  score(te, rep(baseline, nrow(te)), "baseline_v2"),
  score(te, pred_te_glm2, "glm_v2"),
  score(te, pred_te_xgb2, "xgboost_v2")
)
print(test_scores)

scores_v2 <- rbind(cbind(split = "valid", val_scores),
                   cbind(split = "test",  test_scores))
scores_v2$version <- "v2"
fwrite(scores_v2, "reports/model_scores_v2.csv")

# Preserve the original comparison alongside the extended specification.
v1 <- fread("reports/model_scores_v1.csv")
v1[, version := "v1"]
scores_v2_dt <- as.data.table(scores_v2)
combined <- rbindlist(list(v1, scores_v2_dt), use.names = TRUE, fill = TRUE)
fwrite(combined, "reports/model_scores_combined.csv")
print(combined)

fwrite(data.table(
  IDpol = te$IDpol, Exposure = te$Exposure, paid_n = te$paid_n,
  loss = te$loss, VehAge = te$VehAge, VehAgeBand = as.character(te$VehAgeBand),
  DrivAge = te$DrivAge, DrivAgeBand = as.character(te$DrivAgeBand),
  Area = as.character(te$Area), Region = as.character(te$Region),
  glm = pred_te_glm2, xgboost = pred_te_xgb2
), "data/processed/test_predictions_v2.csv")

saveRDS(list(f2 = f2, s2 = s2, bst = bst, baseline = baseline,
             best_depth = best_depth, best_rounds = best_rounds),
        "model/fitted_models_v2.rds")

cat("wrote reports/model_scores_v2.csv, reports/model_scores_combined.csv,",
    "data/processed/test_predictions_v2.csv, model/fitted_models_v2.rds\n")
