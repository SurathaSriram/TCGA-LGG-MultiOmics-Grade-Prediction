
library(ggplot2)

cv <- read.csv("results/diablo/diablo_keepx_sweep_summary.csv")

cv_long <- data.frame(
  keepX = rep(cv$requested_keepX, 3),
  Metric = rep(
    c("Accuracy", "Macro F1", "AUROC"),
    each = nrow(cv)
  ),
  Score = c(cv$accuracy, cv$macro_f1, cv$auroc)
)

p1 <- ggplot(
  cv_long,
  aes(x = factor(keepX), y = Score,
      color = Metric, group = Metric)
) +
  geom_line(linewidth = 1) +
  geom_point(size = 3) +
  labs(
    title = "DIABLO Hyperparameter Tuning",
    x = "keepX",
    y = "Mean Cross-Validation Score"
  ) +
  theme_minimal(base_size = 14)

print(p1)

ggsave(
  "results/diablo/diablo_keepx_sweep.png",
  plot = p1,
  width = 8,
  height = 5,
  dpi = 300
)


test <- read.csv("results/diablo/diablo_final_test_results.csv")

best_cv <- cv[cv$requested_keepX == test$keepX[1], ]

comparison <- data.frame(
  Metric = rep(c("Accuracy", "Macro F1", "AUROC"), 2),
  Dataset = rep(c("Cross-validation", "Held-out Test"), each = 3),
  Score = c(
    best_cv$accuracy,
    best_cv$macro_f1,
    best_cv$auroc,
    test$accuracy,
    test$macro_f1,
    test$auroc
  )
)

p2 <- ggplot(
  comparison,
  aes(x = Metric, y = Score, fill = Dataset)
) +
  geom_col(position = position_dodge(0.8), width = 0.7) +
  geom_text(
    aes(label = sprintf("%.3f", Score)),
    position = position_dodge(0.8),
    vjust = -0.5,
    size = 4
  ) +
  scale_y_continuous(limits = c(0, 1)) +
  labs(
    title = "DIABLO Model Performance",
    subtitle = paste0(
  "keepX = ", test$keepX[1],
  ", ncomp = ", test$ncomp[1]
),
    x = NULL,
    y = "Score"
  ) +
  theme_minimal(base_size = 14)

print(p2)

ggsave(
  "results/diablo/diablo_final_performance.png",
  plot = p2,
  width = 8,
  height = 5,
  dpi = 300
)
