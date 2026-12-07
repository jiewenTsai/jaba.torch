# 補步後 ν = NA 的 4 案（g237、g288、g292、g303）：為什麼算不出 decrement。重播同 ml_ref（method = "ml"）。
# 記外層 Hessian 是否有限、特徵值、界限上的參數、梯度。用法：Rscript v3_nu_na.R（JABA_SRC：分叉版）
root <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch"
gdir <- file.path(root, "checks", "golden")
suppressMessages(pkgload::load_all(Sys.getenv("JABA_SRC", root), quiet = TRUE))
ns_fork <- environment(jaba)
source(file.path(root, "checks/golden/tools/guard_jaba_ns.R"))
options(jaba.internal_bugs = TRUE)
reg <- utils::read.csv(file.path(gdir, "registry.csv"), stringsAsFactors = FALSE)
build_formals <- names(formals(jaba_build_code))
for (id in c("g237", "g303")) {
  case <- read_case(file.path(gdir, reg$path[reg$id == id]), id, ns_fork)
  a <- case$args
  m0 <- if (is.null(a$method)) NA_character_ else match_method(a$method)
  if (is.na(m0) || m0 != "ml") {
    keep <- intersect(names(a), setdiff(build_formals, c("method", "...")))
    nms <- if (is.null(names(a))) rep("", length(a)) else names(a)
    a <- c(a[which(nms == "" | is.na(nms))], a[keep])
    a$bayes <- NULL
  }
  a$method <- "ml"
  if (!is.null(case$seed)) assign(".Random.seed", case$seed, envir = globalenv())
  f <- suppressWarnings(suppressMessages(do.call(jaba_build_code, a, quote = TRUE)))
  p <- f$par
  free <- !at_bound(p, f$model$lower, f$model$upper)
  h <- tryCatch(outer_hessian(f$model$obj, p, which(free)), error = function(e) conditionMessage(e))
  g <- as.numeric(f$model$obj$gr(p))
  cat(sprintf("%s class %s n_par %d at bound %d weights %s | polish nu_before %s nu %s moved %s\n", id,
    class(f)[1], length(p), sum(!free), !is.null(f$weights), format(f$opt$polish$nu_before), format(f$opt$polish$nu),
    f$opt$polish$moved))
  if (is.character(h)) {
    cat("  outer_hessian error:", h, "\n")
  } else {
    ev <- eigen((h + t(h)) / 2, symmetric = TRUE, only.values = TRUE)$values
    cat(sprintf("  H finite %s, eigen min %.3g max %.3g, n negative %d; max|g| free %.3g\n", all(is.finite(h)),
      min(ev), max(ev), sum(ev < 0), max(abs(g[free]))))
    if (any(!is.finite(h))) cat("  non-finite H entries for:", unique(names(p)[which(free)][which(!is.finite(h), arr.ind = TRUE)[, 1]]), "\n")
  }
  if (!is.character(h)) {
    hs <- (h + t(h)) / 2
    ad <- !is.null(ad_hessian(f$model$obj, p))
    e <- eigen(hs, symmetric = TRUE)
    k <- length(e$values)
    v <- e$vectors[, k]
    top <- order(-abs(v))[1:min(4, k)]
    cat(sprintf("  [W] AD Hessian %s; two smallest eigen %.3g %.3g; |lambda_min|/lambda_max %.2g\n", ad, e$values[k], e$values[k - 1], abs(e$values[k]) / e$values[1]))
    cat("  [W] null direction loadings:", paste(sprintf("%s=%.3f", names(p)[which(free)][top], v[top]), collapse = " "), "\n")
    gf <- g[free]
    keep <- e$values > 1e-7 * e$values[1]
    nu_plus <- sqrt(sum((crossprod(e$vectors[, keep, drop = FALSE], gf))^2 / e$values[keep]))
    cat(sprintf("  [W] decrement on the identified subspace (eigen > 1e-7 max): %.3g; gradient along null dir %.3g\n", nu_plus, sum(v * gf)))
    hs2 <- outer_hessian(f$model$obj, p, which(free))
    cat(sprintf("  [W] repeat Hessian max abs diff %.3g\n", max(abs(hs2 - h))))
  }
  cat("  test:", reg$test[reg$id == id], "\n")
}
