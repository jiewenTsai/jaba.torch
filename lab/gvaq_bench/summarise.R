# summarise.R：讀 results/，算和論文 make_report.R 相同的量數，並對 plan.md 的 P1–P3 判定
suppressMessages(library(dplyr))
source("mgrm_dsl.R")
design <- design_v3()
paper <- read.csv(file.path(paper_root, "report/performance.csv"))

measure_cell <- function(cell) {
  files <- list.files(file.path("results", sprintf("cell%d", cell)), full.names = TRUE)
  if (length(files) == 0) return(NULL)
  res <- lapply(files, readRDS)
  tr <- make_truth(design$K[cell], design$rho[cell], cell)
  a <- tr$a
  J <- length(a)
  ok <- vapply(res, \(r) is.null(r$error) && isTRUE(r$maxgrad < 1e-3) && isTRUE(r$min_eig > 1e-8 * r$max_eig), logical(1))
  A <- t(vapply(res, \(r) if (is.null(r$error)) r$a else rep(NA_real_, J), numeric(J)))
  S <- t(vapply(res, \(r) if (is.null(r$error)) r$se_a else rep(NA_real_, J), numeric(J)))
  A[!ok, ] <- NA
  S[!ok, ] <- NA
  n_rep <- nrow(A)
  bias_j <- colMeans(A, na.rm = TRUE) - a
  set.seed(1)
  boot_mab <- replicate(1000, {
    i <- sample(n_rep, replace = TRUE)
    mean(abs(colMeans(A[i, , drop = FALSE], na.rm = TRUE) - a))
  })
  hit <- abs(A - matrix(a, n_rep, J, byrow = TRUE)) <= 1.96 * S
  cover <- mean(hit, na.rm = TRUE)
  n_int <- sum(!is.na(hit))
  secs <- vapply(res, \(r) r$seconds %||% NA_real_, numeric(1))
  tibble(cell = cell, K = design$K[cell], N = design$N[cell], rho = design$rho[cell], n_rep = n_rep,
         mab = mean(abs(bias_j)), mab_mcse = sd(boot_mab), cover = cover, cover_mcse = sqrt(cover * (1 - cover) / n_int),
         fail = mean(!ok), sec_median = median(secs, na.rm = TRUE))
}
`%||%` <- function(x, y) if (is.null(x)) y else x

torch_tab <- bind_rows(lapply(design$cell, measure_cell))
ref <- function(method, measure) {
  paper |> filter(method == !!method, measure == !!measure) |> select(cell, estimate, mcse)
}
hand_mab <- ref("GVAQ_hand_start_sumscore", "MAB_a") |> rename(p_mab = estimate, p_mab_mcse = mcse)
hand_cov <- ref("GVAQ_hand_start_sumscore", "coverage_a") |> rename(p_cover = estimate) |> select(cell, p_cover)
hand_fail <- ref("GVAQ_hand_start_sumscore", "fail_rate") |> rename(p_fail = estimate) |> select(cell, p_fail)
vi_mab <- ref("GVAQ", "MAB_a") |> rename(vi_mab = estimate) |> select(cell, vi_mab)

tab <- torch_tab |>
  left_join(hand_mab, by = "cell") |>
  left_join(hand_cov, by = "cell") |>
  left_join(hand_fail, by = "cell") |>
  left_join(vi_mab, by = "cell") |>
  mutate(P1 = abs(mab - p_mab) <= 2 * sqrt(mab_mcse^2 + p_mab_mcse^2),
         P2 = cover >= .925 & cover <= .975,
         P3 = fail <= p_fail + .05)
print(as.data.frame(tab), digits = 3)
write.csv(tab, "results/summary.csv", row.names = FALSE)
