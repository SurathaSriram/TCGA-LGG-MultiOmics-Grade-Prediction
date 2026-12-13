
library(arrow)
library(mixOmics)

set.seed(42)
dir.create("results/diablo", recursive = TRUE, showWarnings = FALSE)

# ============================================================
# STEP 1: LOAD DATA
# ============================================================

splits <- read.csv(
  "data/splits/tcga_lgg_data_splits.csv",
  stringsAsFactors = FALSE
)

data_dir <- "data/diablo"

read_omics <- function(name, split) {
  as.data.frame(
    read_parquet(
      file.path(data_dir, paste0(name, "_", split, ".parquet"))
    )
  )
}

omics_names <- c("rna", "mirna", "meth")

train_frames <- lapply(
  omics_names, read_omics, split = "train"
)

test_frames <- lapply(
  omics_names, read_omics, split = "test"
)

names(train_frames) <- omics_names
names(test_frames) <- omics_names

cat("\nData loaded successfully!\n")


# ============================================================
# STEP 2: ALIGN PATIENTS
# ============================================================

stopifnot(
  all(c("patient_id", "label", "split", "fold") %in% names(splits)),
  !anyDuplicated(splits$patient_id),
  all(splits$split %in% c("dev", "test"))
)

dev_info <- splits[splits$split == "dev", , drop = FALSE]
test_info <- splits[splits$split == "test", , drop = FALSE]

align_patients <- function(df, ids) {

  stopifnot("patient_id" %in% names(df))

  df$patient_id <- as.character(df$patient_id)
  ids <- as.character(ids)

  stopifnot(
    !anyDuplicated(df$patient_id),
    nrow(df) == length(ids),
    setequal(df$patient_id, ids)
  )

  df <- df[match(ids, df$patient_id), , drop = FALSE]

  stopifnot(identical(df$patient_id, ids))

  return(df)
}

train_frames <- lapply(
  train_frames, align_patients, ids = dev_info$patient_id
)

test_frames <- lapply(
  test_frames, align_patients, ids = test_info$patient_id
)

cat("\nAll patients aligned successfully!\n")


# ============================================================
# STEP 3: CREATE FEATURE MATRICES AND LABELS
# ============================================================

make_matrix <- function(df) {

  X <- as.matrix(
    df[, names(df) != "patient_id", drop = FALSE]
  )

  stopifnot(
    is.numeric(X),
    !anyNA(X),
    all(is.finite(X))
  )

  return(X)
}

X_dev <- lapply(train_frames, make_matrix)

Y <- factor(as.character(dev_info$label))
folds <- dev_info$fold

stopifnot(
  nlevels(Y) == 2,
  !anyNA(Y),
  !anyNA(folds),
  length(unique(folds)) == 5
)

cat("\nDevelopment patients:", length(Y), "\n")
cat("Test patients:", nrow(test_info), "\n")

cat("\nAvailable features:\n")
print(sapply(X_dev, ncol))

cat("\nDevelopment labels:\n")
print(table(Y))

cat("\nCross-validation folds:\n")
print(table(folds))


# ============================================================
# STEP 4: DEFINE keepX PARAMETER SWEEP
# ============================================================

keepX_values <- c(10, 100, 200, 500)

ncomp <- 2

cat("\nkeepX values to test:\n")
print(keepX_values)


# ============================================================
# STEP 5: REMOVE CONSTANT FEATURES AND STANDARDIZE
# ============================================================

# No Top-K variance ranking is performed.
# Only constant features are removed.
# All preprocessing uses training patients within each fold.

prepare_fold <- function(train, val) {

  sds <- apply(train, 2, sd)

  valid <- which(
    is.finite(sds) & sds > 1e-12
  )

  if (length(valid) == 0) {
    stop("No nonconstant features remain.")
  }

  train <- train[, valid, drop = FALSE]
  val <- val[, valid, drop = FALSE]

  means <- colMeans(train)
  sd_train <- sds[valid]

  train_scaled <- sweep(
    sweep(train, 2, means, "-"),
    2, sd_train, "/"
  )

  val_scaled <- sweep(
    sweep(val, 2, means, "-"),
    2, sd_train, "/"
  )

  return(list(
    train = train_scaled,
    val = val_scaled,
    n = length(valid)
  ))
}


# ============================================================
# STEP 6: CALCULATE PERFORMANCE METRICS
# ============================================================

calculate_metrics <- function(actual, predicted, scores, classes) {

  actual <- as.character(actual)
  predicted <- as.character(predicted)

  stopifnot(
    length(actual) == length(predicted),
    length(actual) == length(scores),
    all(predicted %in% classes),
    all(is.finite(scores))
  )

  # Accuracy
  accuracy <- mean(actual == predicted)

  # Macro F1
  f1_scores <- sapply(classes, function(cls) {

    tp <- sum(actual == cls & predicted == cls)
    fp <- sum(actual != cls & predicted == cls)
    fn <- sum(actual == cls & predicted != cls)

    if (2 * tp + fp + fn == 0) {
      return(0)
    }

    return(2 * tp / (2 * tp + fp + fn))
  })

  macro_f1 <- mean(f1_scores)

  # AUROC
  positive <- actual == classes[2]

  n_pos <- sum(positive)
  n_neg <- sum(!positive)

  if (n_pos == 0 || n_neg == 0) {

    auc <- NA_real_

  } else {

    ranks <- rank(scores, ties.method = "average")

    auc <- (
      sum(ranks[positive]) -
      n_pos * (n_pos + 1) / 2
    ) / (n_pos * n_neg)
  }

  return(data.frame(
    accuracy = accuracy,
    macro_f1 = macro_f1,
    auroc = auc
  ))
}


# ============================================================
# STEP 7: EXTRACT COMBINED DIABLO PREDICTIONS
# ============================================================

extract_predictions <- function(pred, component, classes) {

  vote <- pred$WeightedVote$centroids.dist

  if (is.null(vote)) {
    stop("Missing WeightedVote$centroids.dist. Inspect str(pred).")
  }

  if (is.matrix(vote)) {

    predicted <- vote[, component]

  } else if (is.vector(vote)) {

    predicted <- vote

  } else {

    stop("Unexpected WeightedVote dimensions.")
  }

  wp <- pred$WeightedPredict

  if (length(dim(wp)) != 3) {
    stop("Unexpected WeightedPredict dimensions.")
  }

  if (
    is.null(dimnames(wp)[[2]]) ||
    !classes[2] %in% dimnames(wp)[[2]]
  ) {
    stop("Cannot identify positive-class scores.")
  }

  scores <- wp[, classes[2], component]

  return(list(
    predicted = as.character(predicted),
    scores = as.numeric(scores)
  ))
}


# ============================================================
# STEP 8: RUN keepX SWEEP WITH 5-FOLD CROSS-VALIDATION
# ============================================================

results <- data.frame()

for (requested_keepX in keepX_values) {

  cat("\n====================================\n")
  cat("TESTING keepX =", requested_keepX, "\n")
  cat("====================================\n")

  for (fold in sort(unique(folds))) {

    cat("\nRunning fold:", fold, "\n")

    train_idx <- which(folds != fold)
    val_idx <- which(folds == fold)

    # Prepare all three omics datasets.
    prepared <- lapply(X_dev, function(X) {

      prepare_fold(
        X[train_idx, , drop = FALSE],
        X[val_idx, , drop = FALSE]
      )
    })

    X_train <- lapply(prepared, `[[`, "train")
    X_val <- lapply(prepared, `[[`, "val")

    available <- sapply(prepared, `[[`, "n")

    # keepX cannot exceed the number of available features.
    actual_keepX <- pmin(requested_keepX, available)

    keepX <- lapply(
      as.list(actual_keepX),
      function(k) rep(as.integer(k), ncomp)
    )

    names(keepX) <- names(X_dev)

    cat(
      "Actual keepX:",
      paste(
        names(actual_keepX),
        actual_keepX,
        collapse = ", "
      ),
      "\n"
    )

    # Train DIABLO.
    model <- block.splsda(
      X = X_train,
      Y = Y[train_idx],
      ncomp = ncomp,
      keepX = keepX,
      scale = FALSE
    )

    # Predict validation patients.
    pred <- predict(
      model,
      newdata = X_val,
      dist = "centroids.dist"
    )

    prediction <- extract_predictions(
      pred,
      ncomp,
      levels(Y)
    )

    # Calculate metrics.
    metrics <- calculate_metrics(
      actual = Y[val_idx],
      predicted = prediction$predicted,
      scores = prediction$scores,
      classes = levels(Y)
    )

    # Save fold results.
    fold_result <- data.frame(
      requested_keepX = requested_keepX,
      fold = fold,
      rna_keepX = unname(actual_keepX["rna"]),
      mirna_keepX = unname(actual_keepX["mirna"]),
      meth_keepX = unname(actual_keepX["meth"]),
      accuracy = metrics$accuracy,
      macro_f1 = metrics$macro_f1,
      auroc = metrics$auroc
    )

    results <- rbind(results, fold_result)

    cat(
      "Accuracy:", round(metrics$accuracy, 4),
      "| Macro F1:", round(metrics$macro_f1, 4),
      "| AUROC:", round(metrics$auroc, 4),
      "\n"
    )
  }
}


# ============================================================
# STEP 9: SUMMARIZE keepX SWEEP
# ============================================================

summary_results <- aggregate(
  cbind(accuracy, macro_f1, auroc) ~ requested_keepX,
  data = results,
  FUN = mean
)

cat("\n====================================\n")
cat("DIABLO keepX SWEEP RESULTS\n")
cat("====================================\n")

print(summary_results)


# ============================================================
# STEP 10: SAVE RESULTS
# ============================================================

write.csv(
  results,
  "results/diablo/diablo_keepx_cv_results.csv",
  row.names = FALSE
)

write.csv(
  summary_results,
  "results/diablo/diablo_keepx_sweep_summary.csv",
  row.names = FALSE
)

cat("\nResults saved successfully!\n")



# ============================================================
# STEP 11: SELECT BEST keepX
# ============================================================

# Select the keepX with the highest validation accuracy.
best_keepX <- summary_results$requested_keepX[
  which.max(summary_results$accuracy)
]


# ============================================================
# STEP 12: PREPARE DEVELOPMENT AND TEST DATA
# ============================================================

X_test <- lapply(test_frames, make_matrix)

Y_test <- factor(
  as.character(test_info$label),
  levels = levels(Y)
)

stopifnot(!anyNA(Y_test))

# Check that development and test features match.
for (name in omics_names) {

  stopifnot(
    !anyDuplicated(colnames(X_dev[[name]])),
    !anyDuplicated(colnames(X_test[[name]])),
    setequal(
      colnames(X_dev[[name]]),
      colnames(X_test[[name]])
    )
  )

  # Ensure features are in the same order.
  X_test[[name]] <- X_test[[name]][
    , colnames(X_dev[[name]]), drop = FALSE
  ]
}

# Remove constant features and standardize using
# all development patients only.

final_prepared <- lapply(omics_names, function(name) {

  prepare_fold(
    X_dev[[name]],
    X_test[[name]]
  )
})

names(final_prepared) <- omics_names

X_final_train <- lapply(
  final_prepared, `[[`, "train"
)

X_final_test <- lapply(
  final_prepared, `[[`, "val"
)

cat("\nFinal training patients:", length(Y), "\n")
cat("Final test patients:", length(Y_test), "\n")


# ============================================================
# STEP 13: SET FINAL keepX
# ============================================================

available <- sapply(final_prepared, `[[`, "n")

actual_keepX <- pmin(best_keepX, available)

final_keepX <- lapply(
  as.list(actual_keepX),
  function(k) rep(as.integer(k), ncomp)
)

names(final_keepX) <- omics_names

cat("\nFinal keepX:\n")
print(final_keepX)


# ============================================================
# STEP 14: TRAIN FINAL DIABLO MODEL
# ============================================================

set.seed(42)

final_model <- block.splsda(
  X = X_final_train,
  Y = Y,
  ncomp = ncomp,
  keepX = final_keepX,
  scale = FALSE
)

cat("\nFinal DIABLO model trained successfully!\n")


# ============================================================
# STEP 15: PREDICT HELD-OUT TEST PATIENTS
# ============================================================

test_pred <- predict(
  final_model,
  newdata = X_final_test,
  dist = "centroids.dist"
)

test_prediction <- extract_predictions(
  test_pred,
  ncomp,
  levels(Y)
)


# ============================================================
# STEP 16: CALCULATE FINAL TEST METRICS
# ============================================================

test_metrics <- calculate_metrics(
  actual = Y_test,
  predicted = test_prediction$predicted,
  scores = test_prediction$scores,
  classes = levels(Y)
)

final_results <- data.frame(
  model = "DIABLO",
  keepX = best_keepX,
  ncomp = ncomp,
  accuracy = test_metrics$accuracy,
  macro_f1 = test_metrics$macro_f1,
  auroc = test_metrics$auroc
)

cat("\n====================================\n")
cat("FINAL DIABLO TEST RESULTS\n")
cat("====================================\n")

print(final_results)


# ============================================================
# STEP 17: SAVE FINAL TEST RESULTS
# ============================================================

write.csv(
  final_results,
  "results/diablo/diablo_final_test_results.csv",
  row.names = FALSE
)

cat("\nFinal test results saved successfully!\n")
