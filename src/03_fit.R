suppressPackageStartupMessages({
  library(data.table)
  library(xgboost)
  library(Matrix)
})

dir.create("reports", showWarnings = FALSE)
dir.create("model",   showWarnings = FALSE)

policy <- fread("data/processed/policy.csv")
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
for (col in c("Area", "Region", "VehBrand", "VehGas")) {
  tr[[col]] <- factor(tr[[col]])
  va[[col]] <- set_levels(tr[[col]], va[[col]])
  te[[col]] <- set_levels(tr[[col]], te[[col]])
}

baseline <- sum(tr$loss) / sum(tr$Exposure)
cat(sprintf("baseline pure premium per vehicle-year: %.4f\n", baseline))

f <- glm(paid_n ~ VehAge + BonusMalus + Area + offset(log(Exposure)),
         data = tr, family = poisson(link = "log"))
s <- glm(I(loss / paid_n) ~ VehAge + BonusMalus + Area,
         data = subset(tr, paid_n > 0), weights = paid_n,
         family = Gamma(link = "log"))

predict_glm <- function(d) {
  unit <- copy(d); unit[, Exposure := 1]
  predict(f, newdata = unit, type = "response") *
    predict(s, newdata = unit, type = "response")
}

form <- ~ VehAge + BonusMalus + Area
make_X <- function(d) sparse.model.matrix(form, data = d)

dtrain <- xgb.DMatrix(make_X(tr), label = tr$loss / tr$Exposure, weight = tr$Exposure)
dvalid <- xgb.DMatrix(make_X(va), label = va$loss / va$Exposure, weight = va$Exposure)
dtest  <- xgb.DMatrix(make_X(te), label = te$loss / te$Exposure, weight = te$Exposure)

params <- list(
  objective = "reg:tweedie",
  tweedie_variance_power = 1.5,
  eval_metric = "tweedie-nloglik@1.5",
  eta = 0.05,
  max_depth = 3,
  seed = 42,
  nthread = 1
)

set.seed(42)
bst_cv <- xgb.train(
  params = params,
  data = dtrain,
  nrounds = 500,
  evals = list(valid = dvalid),
  early_stopping_rounds = 20,
  verbose = 1,
  print_every_n = 50
)

best_iter <- xgb.attributes(bst_cv)$best_iteration
best_n <- if (is.null(best_iter)) 500L else as.integer(best_iter)
cat("selected rounds:", best_n, "\n")

bst <- bst_cv

predict_xgb <- function(d) {
  predict(bst, d, iteration_range = c(1L, best_n))
}

tweedie_dev <- function(y, m) {
  m <- pmax(m, 1e-9)
  4 * (y / sqrt(m) - 2 * sqrt(y) + sqrt(m))
}

score <- function(d, pred_per_unit, label) {
  pred_annual <- pred_per_unit * d$Exposure
  ratio <- sum(d$loss) / sum(pred_annual)
  dev <- sum(tweedie_dev(d$loss, pred_annual)) / sum(d$Exposure)
  cat(sprintf("%-10s  obs/pred %.4f  mean dev/exposure %.4f\n", label, ratio, dev))
  data.frame(model = label, obs_pred_ratio = ratio, weighted_deviance = dev)
}

pred_va_glm <- predict_glm(va)
pred_va_xgb <- predict_xgb(dvalid)
val_scores <- rbind(
  score(va, rep(baseline, nrow(va)), "baseline"),
  score(va, pred_va_glm, "glm"),
  score(va, pred_va_xgb, "xgboost")
)
print(val_scores)
cat("\nModel choice frozen before opening test results.\n\n")

pred_te_glm <- predict_glm(te)
pred_te_xgb <- predict_xgb(dtest)
test_scores <- rbind(
  score(te, rep(baseline, nrow(te)), "baseline"),
  score(te, pred_te_glm, "glm"),
  score(te, pred_te_xgb, "xgboost")
)
print(test_scores)

scores <- rbind(cbind(split = "valid", val_scores),
                cbind(split = "test",  test_scores))
fwrite(scores, "reports/model_scores.csv")

fwrite(data.table(
  IDpol = te$IDpol, Exposure = te$Exposure, paid_n = te$paid_n,
  loss = te$loss, VehAge = te$VehAge,
  Area = as.character(te$Area), Region = as.character(te$Region),
  glm = pred_te_glm, xgboost = pred_te_xgb
), "data/processed/test_predictions.csv")

saveRDS(list(f = f, s = s, bst = bst, baseline = baseline),
        "model/fitted_models.rds")
cat("wrote reports/model_scores.csv, data/processed/test_predictions.csv, model/fitted_models.rds\n")
