# The MALA and ChEES-HMC studies here and the random-walk MH study in jaba.rtmb (bench/sbc/sbc_mh.R) use the same
# seeds, model and prior, so replication i has the same data in all three. If the three samplers draw from the
# same posterior, their ranks of the same true value agree up to the noise of 99 draws.
#   Rscript bench/sbc/compare_samplers.R [path to jaba.rtmb/bench/sbc/results]
# Prints, for each pair of samplers and each quantity: the correlation of the ranks, the mean difference
# (in rank units, 0..99) with its standard error, and the SD of the difference. For two exact samplers with
# independent draws the SD of the difference is about sqrt(2 * 99 * p * (1 - p)) averaged over p, near 5.7.
here <- local({a <- grep("^--file=", commandArgs(FALSE), value = TRUE); if (length(a)) dirname(normalizePath(sub("^--file=", "", a[1]))) else "bench/sbc"})
args <- commandArgs(TRUE)
rtmb <- if (length(args) >= 1) args[1] else file.path(here, "..", "..", "..", "jaba.rtmb", "bench", "sbc", "results")
files <- c(mh = file.path(rtmb, "mh_2pl_ranks.csv"), mala = file.path(here, "results", "mala_2pl_ranks.csv"),
  chees_hmc = file.path(here, "results", "chees_hmc_2pl_ranks.csv"))
files <- files[file.exists(files)]
r <- lapply(files, utils::read.csv, check.names = FALSE)
for (nm in names(r)) names(r[[nm]]) <- sub("^log\\((a\\[[0-9]+\\])\\)$", "\\1", names(r[[nm]]))   # MH reports log(a): same ranks
out <- list()
pairs <- utils::combn(names(r), 2, simplify = FALSE)
for (pr in pairs) {
  a <- r[[pr[1]]]
  b <- r[[pr[2]]]
  m <- merge(a, b, by = c("rep", "seed"), suffixes = c(".x", ".y"))
  for (q in setdiff(names(a), c("rep", "seed"))) {
    d <- m[[paste0(q, ".x")]] - m[[paste0(q, ".y")]]
    out[[length(out) + 1]] <- data.frame(pair = paste(pr, collapse = " - "), quantity = q, n = nrow(m),
      cor = stats::cor(m[[paste0(q, ".x")]], m[[paste0(q, ".y")]]), mean_diff = mean(d),
      se = stats::sd(d) / sqrt(nrow(m)), sd_diff = stats::sd(d))
  }
}
out <- do.call(rbind, out)
utils::write.csv(out, file.path(here, "results", "compare_samplers.csv"), row.names = FALSE)
print(out, digits = 3, row.names = FALSE)
