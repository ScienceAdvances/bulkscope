# Reference pairwise tests computed with R stats::wilcox.test and stats::t.test.
# Run from the repository root: Rscript tests/fixtures/generate_pairwise_reference.R
options(digits = 17)

set.seed(20261219)
ctrl <- round(rnorm(6, 5.0, 0.8), 3)
low <- round(rnorm(7, 5.8, 0.9), 3)
mid <- round(rnorm(6, 7.0, 1.0), 3)
high <- round(rnorm(8, 9.5, 1.1), 3)
# Deliberate cross-group tie exercises the normal-approximation branch.
high[2] <- mid[1]

unpaired <- data.frame(
  sample = sprintf("u%02d", seq_len(length(ctrl) + length(low) + length(mid) + length(high))),
  group = c(rep("ctrl", length(ctrl)), rep("low", length(low)),
            rep("mid", length(mid)), rep("high", length(high))),
  value = c(ctrl, low, mid, high)
)
write.csv(unpaired, "tests/fixtures/pairwise_input.csv", row.names = FALSE)

pre <- round(rnorm(7, 6.0, 1.0), 3)
# One zero difference and one tied absolute difference exercise zero/tie handling.
post <- round(pre + c(0.0, 0.5, -0.5, 0.8, 0.3, 2.1, -1.2), 3)
paired_df <- data.frame(
  sample = sprintf("p%02d", seq_len(length(pre))),
  group = c(rep("pre", length(pre)), rep("post", length(post))),
  value = c(pre, post)
)
write.csv(paired_df, "tests/fixtures/pairwise_paired_input.csv", row.names = FALSE)

run_test <- function(method, a, b, paired, alternative) {
  if (method == "wilcoxon") {
    fit <- suppressWarnings(wilcox.test(a, b, paired = paired, alternative = alternative))
  } else {
    fit <- t.test(a, b, paired = paired, var.equal = FALSE, alternative = alternative)
  }
  c(statistic = unname(fit$statistic), p_value = unname(fit$p.value))
}

rows <- list()
add_family <- function(dataset, data, method, paired, alternative = "two.sided") {
  levels <- unique(data$group)
  if (paired) {
    pairs <- list(c("pre", "post"))
  } else {
    pairs <- combn(levels, 2, simplify = FALSE)
  }
  family <- lapply(pairs, function(pair) {
    a <- data$value[data$group == pair[1]]
    b <- data$value[data$group == pair[2]]
    values <- run_test(method, a, b, paired, alternative)
    data.frame(
      dataset = dataset, group1 = pair[1], group2 = pair[2], method = method,
      paired = paired, alternative = alternative, n1 = length(a), n2 = length(b),
      statistic = values[["statistic"]], p_value = values[["p_value"]]
    )
  })
  family <- do.call(rbind, family)
  family$p_adj_holm <- p.adjust(family$p_value, method = "holm")
  family$p_adj_bh <- p.adjust(family$p_value, method = "BH")
  rows[[length(rows) + 1]] <<- family
}

for (method in c("wilcoxon", "t")) {
  add_family("unpaired", unpaired, method, FALSE)
  add_family("paired", paired_df, method, TRUE)
}
add_family("unpaired_one_sided", unpaired[unpaired$group %in% c("ctrl", "high"), ],
           "wilcoxon", FALSE, "less")
add_family("unpaired_one_sided", unpaired[unpaired$group %in% c("ctrl", "high"), ],
           "t", FALSE, "less")

reference <- do.call(rbind, rows)
write.csv(reference, "tests/fixtures/pairwise_reference.csv", row.names = FALSE)
