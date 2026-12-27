# 使用者在模式裡寫的計算方法：具名字串，變數 → 寫的字（vi() 與 variational() 照原樣）。rules 是 jaba.ir 讀到的，
# jaba_model(inference = ) 給的只在那裡。latent() 是「自動選」，不是一種方法
jaba_marks <- function(dsl, rules) {
  rules <- vapply(rules, `[[`, character(1), "rule")
  rules <- rules[rules %in% c("quadrature", "laplace", "vi")]
  out <- ifelse(rules == "vi", "variational", rules)
  for (s in jaba_statements(dsl)) {
    v <- if (is.name(s[[2L]])) as.character(s[[2L]]) else next
    if (v %in% names(rules) && identical(rules[[v]], "vi") && identical(jaba_unpipe(s[[3L]])$how, "vi")) out[[v]] <- "vi"
  }
  out
}

# 模式裡寫的方法沒有照用時的說明：shared 共用層只用一種方法；unit 單位層的 variational() 改用求積或 Laplace；
# points 四維以上改用 Halton 點，標記裡的點數沒有用到。引數直接指名方法時（method = "elbo" 配 quadrature()、psi = "cvi" 配
# laplace()）是使用者自己選的，不說。gms：一個模組，或 jaba_cut() 兩步的兩個模組（合成一則）
jaba_mark_notes <- function(gms, sp, method = "mml", cut = FALSE) {
  marks <- unlist(lapply(gms, \(g) g$marks))
  marks <- marks[!duplicated(names(marks))]
  if (!length(marks)) return(character())
  nm <- function(v) paste(sprintf("`%s`", v), collapse = ", ")
  # "`a`, `b` are marked laplace() and `c` is marked variational()"
  written <- function(v) paste(vapply(unique(marks[v]), \(m) {
    w <- v[marks[v] == m]
    sprintf("%s %s marked %s()", nm(w), if (length(w) > 1L) "are" else "is", m)
  }, character(1)), collapse = " and ")
  # 第二步的共用變數最完整，照它的順序
  shared <- unique(unlist(lapply(rev(gms), `[[`, "psi")))
  vi <- names(marks)[marks %in% c("vi", "variational")]
  vi_shared <- intersect(shared, vi)
  other <- intersect(shared, names(marks)[marks == "laplace"])
  cvi <- identical(sp$psi_method, "cvi")
  out <- character()
  if (cvi && length(vi_shared) && length(other)) {
    out[["shared"]] <- sprintf("%s. One method is used for all shared variables: collapsed variational inference for %s%s",
      written(intersect(shared, c(other, vi_shared))), nm(shared), if (cut) "" else ". psi = \"laplace\" uses the Laplace approximation for them")
  } else if (!cvi && length(vi_shared)) {
    out[["shared"]] <- sprintf("%s, but %s uses the Laplace approximation%s%s", written(vi_shared),
      if (cut) "jaba_cut()" else "psi = \"laplace\"", if (length(shared) > length(vi_shared)) sprintf(" for all shared variables (%s)", nm(shared)) else "",
      if (cut) "" else ". psi = \"auto\" uses collapsed variational inference")
  }
  d <- max(0L, unlist(lapply(gms, \(g) as.integer(g$d %||% 0L))))
  halton <- identical(sp$nodes, "halton") || (d >= 4L && !isTRUE(sp$points_given) && !identical(sp$nodes, "grid"))
  by_args <- method %in% c("elbo", "iwvi")
  vi_unit <- setdiff(vi, shared)
  if (length(vi_unit) && !by_args) {
    out[["unit"]] <- sprintf("%s, but %s uses %s%s", written(vi_unit), if (cut) "jaba_cut()" else sprintf("method = \"%s\"", method),
      if (method == "laplace" || (!halton && identical(as.integer(sp$points), 1L))) "the Laplace approximation" else
        if (halton) "adaptive quasi-Monte Carlo" else "adaptive quadrature",
      if (cut) "" else if (length(shared)) sprintf(". method = \"elbo\" is not available with shared variables (%s)", nm(shared)) else
        ". method = \"elbo\" uses the variational approximation")
  }
  pts <- Filter(\(v) !v %in% shared && !is.null(unlist(lapply(gms, \(g) g$rules[[v]]$points))), names(marks)[marks == "quadrature"])
  if (length(pts) && d >= 4L && halton && !by_args && method != "laplace") {
    k <- max(unlist(lapply(gms, \(g) lapply(pts, \(v) as.integer(g$rules[[v]]$points)))))
    out[["points"]] <- sprintf(paste0("%s %s marked quadrature(points = ), but with %d latent variables per unit the integral uses quasi-Monte Carlo ",
      "(Halton) points and not a grid. points = %d uses a grid with %d points in each dimension"),
      nm(pts), if (length(pts) > 1L) "are" else "is", d, k, k)
  }
  out
}

# 每個潛在變項實際用的計算方法、生效的先驗與標準誤的意義，一行一件事（records$methods）。
# lumos 的 print() 與 summary() 印這些行
jaba_method_lines <- function(gm, fit, method, map = NULL) {
  gp <- gm$graph_plan
  bk <- gp$buckets %||% list()
  tree <- gp$elim_tree %||% list()
  sp <- fit$spec
  d <- as.integer(gm$d %||% 0L)
  nm <- function(v) paste(sprintf("`%s`", v), collapse = ", ")
  out <- character()
  folded <- intersect(tree$folded_spec, unlist(bk))
  unit <- setdiff(c(bk$quadrature, bk$vi, bk$laplace), c(gm$psi, folded))
  if (length(unit) && d > 0L) {
    K <- as.integer(fit$records$nodes_auto$K %||% sp$K %||% NA_integer_)
    how <- if (method == "iwvi") {
      nw <- fit$records$iwvi$newton_steps
      sprintf("importance-weighted variational (IWVI, %s draws per unit)%s", fit$records$iwvi$K %||% K,
        if (!is.null(fit$records$iwvi$fallback)) ", then the marginal likelihood (MML) optimiser" else if (is.null(nw)) "" else sprintf(", then %d Newton step%s towards the marginal likelihood (MML), largest remaining move %.2g SE",
          as.integer(nw), if (nw == 1L) "" else "s", fit$records$iwvi$left %||% NA_real_))
    } else if (method == "elbo") {
      "variational, one normal distribution per unit (ELBO, a lower bound)"
    } else if (method == "laplace" || (d <= 3L && identical(as.integer(sp$points), 1L))) {
      "Laplace approximation"
    } else if (identical(sp$nodes, "halton") || (d >= 4L && !isTRUE(sp$points_given) && !identical(sp$nodes, "grid"))) {
      sprintf("adaptive quasi-Monte Carlo, %s Halton points for %d dimensions", K, d)
    } else {
      sprintf("adaptive quadrature(%d)%s", as.integer(sp$points), if (d > 1L) sprintf(" in each of %d dimensions", d) else "")
    }
    out <- c(out, sprintf("%s: %s", nm(unit), how))
  }
  if (length(folded)) {
    out <- c(out, sprintf("%s: quadrature(%d) at fixed points around the prior mean, one group at a time", nm(folded), as.integer(tree$folded_points)))
  }
  if (length(bk$enumerate)) out <- c(out, sprintf("%s: exact sum over the classes", nm(bk$enumerate)))
  if (length(gm$psi)) {
    q <- sum(vapply(gm$psi, \(v) as.integer(gm$par[[v]]$numel()), integer(1))) - length(unlist(gm$psi_held))
    out <- c(out, if (identical(sp$psi_method, "cvi")) {
      sprintf("%s: collapsed variational inference (%s draws); the objective estimates a lower bound and is not itself a guaranteed bound",
        nm(gm$psi), fit$records$cvi$S %||% sp$cvi$S %||% 16L)
    } else {
      sprintf("%s: Laplace approximation (%d effects together)", nm(gm$psi), q)
    })
  }
  # 模式裡寫的方法沒有照用的（jaba_mark_notes()，擬合時也說過一次）
  if (length(fit$records$marks)) out <- c(out, paste0("marks: ", fit$records$marks))
  out <- c(out, gm$held_notes)
  if (!is.null(map)) {
    fl <- map$slope_params
    if (length(fl) && identical(map$slope_prior, "float")) {
      own <- map$slope_written[fl]
      out <- c(out, sprintf("slope prior: floating, log %s ~ normal(mean, 0.5) around the mean of the log slopes; %s in the model is not used (slope_prior = \"model\" uses it)",
        nm(fl), paste(sprintf("`%s ~ %s`", fl, own), collapse = ", ")))
    }
    mo <- setdiff(names(map$slope_written), if (identical(map$slope_prior, "float")) fl)
    if (length(mo)) out <- c(out, sprintf("slope prior: the model's, %s", paste(sprintf("`%s ~ %s`", mo, map$slope_written[mo]), collapse = ", ")))
    if (length(map$boundary_avoiding)) {
      out <- c(out, sprintf("boundary: log SD added to the log density for %s, so that no SD is estimated at 0", nm(map$boundary_avoiding)))
    }
    if (length(map$no_boundary)) out <- c(out, paste0("boundary: no term added: ", paste(map$no_boundary, collapse = "; ")))
    if (!is.null(fit$vcov)) {
      out <- c(out, "SE: from the curvature at the posterior mode (a Laplace approximation of the posterior of the outer parameters)")
    }
  }
  some <- function(v) paste0(nm(utils::head(v, 6L)), if (length(v) > 6L) sprintf(" and %d more", length(v) - 6L))
  if (length(b <- fit$records$at_bound)) out <- c(out, sprintf("bounds: %s at a bound of the prior, no standard error there (shown as 0)", some(b)))
  if (length(b <- fit$records$near_bound)) {
    out <- c(out, sprintf("bounds: the 95%% intervals of %s, estimate and SE only, cross a bound of the prior; jaba_draws() gives intervals inside the bounds", some(b)))
  }
  out
}

# Laplace 近似的效果各有幾個二元觀察值（binomial 的一列算 n 個）。用到其他分配的觀察值時不算（NULL）：
# 門檻只對二元資料驗證過
jaba_binary_counts <- function(model, data, v) {
  n <- NULL
  for (s in jaba_statements(model)) {
    r <- s[[3L]]
    if (!is.call(r) || !isTRUE(r$observed) || !v %in% all.vars(r)) next
    fam <- as.character(r[[1L]])[1L]
    if (!fam %in% c("bernoulli", "binomial")) return(NULL)
    y <- tryCatch(eval(s[[2L]], data, model$env), error = \(e) NULL)
    if (is.null(y)) return(NULL)
    w <- if (fam == "binomial") tryCatch(eval(jaba_dist_arg(r, "n"), data, model$env), error = \(e) 1) else 1
    w <- rep_len(as.numeric(w), length(y)) * !is.na(as.numeric(y))
    add <- function(k) {
      new <- setdiff(names(k), names(n))
      n <<- c(n, stats::setNames(numeric(length(new)), new))
      n[names(k)] <<- n[names(k)] + k
    }
    # X %*% v：第 k 個效果看到 X 第 k 欄不是 0 的列
    products <- jaba_matrix_products(r, v)
    for (X in products) {
      X <- tryCatch(as.matrix(eval(X, data, model$env)), error = \(e) NULL)
      if (is.null(X) || nrow(X) != length(y)) return(NULL)
      add(stats::setNames(colSums((X != 0) * w), seq_len(ncol(X))))
    }
    seen <- unique(lapply(jaba_occurrences(r, v), `[[`, "idx"))
    if (length(products) > 0L) seen <- Filter(length, seen)
    for (o in seen) {
      o <- o %||% list()
      ix <- lapply(o[!vapply(seq_along(o), \(k) identical(o[[k]], quote(expr = )), logical(1))], \(i) tryCatch(eval(i, data, model$env), error = \(e) NULL))
      if (any(vapply(ix, is.null, logical(1)))) return(NULL)
      ix <- Filter(\(i) length(i) == length(y), ix)
      key <- if (length(ix)) do.call(paste, ix) else if (!length(o)) as.character(seq_along(y)) else return(NULL)
      add(tapply(w, key, sum))
    }
  }
  if (is.null(n)) NULL else as.numeric(n)
}
# 式子裡每個 X %*% v 的 X
jaba_matrix_products <- function(e, v) {
  if (!is.call(e)) return(list())
  own <- if (identical(e[[1L]], as.name("%*%")) && identical(e[[3L]], as.name(v))) list(e[[2L]])
  c(own, unlist(lapply(as.list(e)[-1L], \(x) if (missing(x)) list() else jaba_matrix_products(x, v)), recursive = FALSE))
}
jaba_check_laplace <- function(model, data, vars, crossed, least = 8, warn = TRUE) {
  if (!inherits(model, "jaba_dsl")) return(NULL)
  if (length(model$data)) data <- utils::modifyList(as.list(model$data), as.list(data %||% list()))
  out <- list()
  for (v in vars) {
    n <- tryCatch(jaba_binary_counts(model, data, v), error = \(e) NULL)
    if (is.null(n) || !length(n)) next
    out[[v]] <- c(min = min(n), median = stats::median(n), max = max(n), effects = length(n))
    if (!warn || stats::median(n) >= least) next
    warning(sprintf(paste0("jaba_fit: the Laplace approximation of `%s` is not accurate here: its %d effects have a median of %g ",
      "binary observations each (%g to %g), below %g. The SD of the effects then tends to come out too small (about 0.7 of its value with ",
      "2 observations, 0.9 with 4). %s"), v, length(n), stats::median(n), min(n), max(n), least,
      if (crossed) {
        sprintf("Compare it with `%s ~ ... |> variational()`, or sample the model with jaba::cond_gibbs().", v)
      } else {
        sprintf("Use `%s ~ ... |> quadrature()` instead.", v)
      }), call. = FALSE)
  }
  if (length(out)) out
}
