# 可信度燈號（design/lights.md；使用者 2026-12-18 同意名稱、印出時多一行、門檻 0.1 與 0.3 SE）。只彙整現有的檢查。
# 判準是估計值會移動幾個 SE；k-hat 只判斷檢查本身可不可靠，所以 k-hat 太高給黃燈，不給紅燈
light_row <- function(part, light, why, advice = "") data.frame(part = part, light = light, why = why, advice = advice)

light_of <- function(x, tol) if (!is.finite(x)) "grey" else if (x <= tol[1L]) "green" else if (x <= tol[2L]) "yellow" else "red"

light_optimizer <- function(fit) {
  re <- strsplit(fit$boundary_reason %||% "", "; ", fixed = TRUE)[[1L]]
  re <- re[nzchar(re) & !grepl("quadrature", re, fixed = TRUE)]
  ill <- grepl("ill-conditioned", re, fixed = TRUE)
  near <- grepl("within 2 SE of a bound", re, fixed = TRUE)
  bad <- c(if (!identical(as.integer(fit$convergence), 0L)) sprintf("optimizer code %s", fit$convergence), re[!ill & !near])
  if (length(bad) > 0L) {
    return(light_row("optimizer", "red", paste(bad, collapse = "; "), "try other starting values, add a prior, or simplify the model"))
  }
  if (any(near)) return(light_row("optimizer", "yellow", re[near][1L], "do not use its Wald interval; see jaba_boundary_lrt()"))
  if (any(ill)) return(light_row("optimizer", "yellow", re[ill][1L], "look for parameters the data hardly identify"))
  if (!isTRUE(fit$pd_hess) && !identical(fit$method, "gva")) {
    return(light_row("optimizer", "yellow", "converged; Hessian not checked", "refit with se = TRUE"))
  }
  light_row("optimizer", "green", "converged, no parameter at a boundary")
}

light_integrate <- function(fit, tol) {
  part <- "integrate()"
  if (identical(fit$method, "gva")) {
    return(light_row(part, "grey", "the ELBO is a lower bound; its bias is not checked", "compare with method = \"map\" or \"ml\""))
  }
  if (is.null(fit$objective$env$quad_info)) return(NULL)
  q <- fit$quad_check
  if (is.null(q)) return(light_row(part, "grey", "no check for this rule"))
  more <- sprintf("use |> integrate(points = %d)", q$q2)
  if (!is.finite(q$diff_q_fit) || abs(q$diff_q_fit) > q$tol) {
    return(light_row(part, "red", sprintf("-logLik changes by %.3g when the centres are recomputed", q$diff_q_fit), more))
  }
  if (!is.finite(q$shift_se)) {
    return(light_row(part, if (isTRUE(q$loglik_ok)) "green" else "yellow",
      sprintf("-logLik changes by %.3g with %d points (shift of the estimates unknown)", q$diff_2q_q, q$q2), if (isTRUE(q$loglik_ok)) "" else more))
  }
  mc <- fit$mc_error$max_ratio %||% 0
  light <- light_of(max(q$shift_se, mc), tol)
  # 重要性抽樣的 Monte Carlo 誤差算不出來時不能當成 0：位移過關也只給灰燈（TE222）
  if (identical(fit$objective$env$quad_info$rule, "is") && is.null(fit$mc_error$max_ratio) && light == "green") {
    return(light_row(part, "grey", sprintf("estimates move by up to %.3f SE with %d points; Monte Carlo error not available",
      q$shift_se, q$q2), "refit with se = TRUE, or raise the points"))
  }
  light_row(part, light, paste0(sprintf("estimates move by up to %.3f SE with %d points", q$shift_se, q$q2),
    if (mc > 0) sprintf("; Monte Carlo error up to %.3f SE", mc)), if (light == "green") "" else more)
}

# 單位很多時一定有幾個 k-hat 超過門檻，看比例：超過 5% 才算檢查不可靠（5% 尚未校準）
light_laplace <- function(fit, level, tol, S, seed, share = 0.05) {
  part <- "laplace()"
  ir <- fit$objective$env$program$meta$ir
  if (length(ir$layer$vars$random) == 0L) return(NULL)
  if (level == "quick") return(light_row(part, "grey", "not checked", "run jaba_lights(fit)"))
  full <- level == "full"
  r <- tryCatch(suppressWarnings(jaba_laplace_check(fit, S = S, seed = seed, shift = full, shift_tol = tol[1L])), error = function(e) e)
  if (inherits(r, "error")) return(light_row(part, "grey", sub("^jaba_laplace_check: ", "", conditionMessage(r))))
  fix <- if (length(r$suggest_integrate) > 0L) {
    sprintf("use %s |> integrate()", paste(r$suggest_integrate, collapse = ", "))
  } else "check with NUTS in jaba"
  why <- sprintf("correction to logLik %.3f (MC SE %.3f)", r$delta, r$delta_se)
  bad_k <- !is.finite(r$pareto_k) | r$pareto_k > r$k_threshold
  if (mean(bad_k) > share || !is.finite(r$delta) || !is.finite(r$delta_se)) {
    return(light_row(part, "yellow", sprintf("the check is unreliable: k-hat above %.2f in %d of %d; %s", r$k_threshold, sum(bad_k),
      length(bad_k), why), fix))
  }
  if (full && !is.null(r$shift_sd)) {
    x <- max(abs(r$shift_sd))
    light <- light_of(x, tol)
    return(light_row(part, light, sprintf("estimates move by up to %.3f SE; %s", x, why), if (light == "green") "" else fix))
  }
  if (abs(r$delta) <= 2 * r$delta_se) return(light_row(part, "green", paste0(why, ", within its error")))
  light_row(part, "yellow", why, if (full) fix else "run jaba_lights(fit, level = \"full\") to see how far the estimates move")
}

light_normal <- function(fit, level, tol, S, seed) {
  part <- "normal approximation"
  nuts <- "use ELGM or profile intervals, or NUTS in jaba"
  o <- fit$elgm_diag$outer_is
  if (is.null(o)) {
    if (level != "full" || !identical(fit$method, "map")) {
      return(light_row(part, "grey", "not checked", if (identical(fit$method, "map")) "run jaba_lights(fit, level = \"full\")" else ""))
    }
    V <- fit$vcov
    d <- length(fit$par)
    if (is.null(V) || any(!is.finite(V))) return(light_row(part, "grey", "no finite vcov"))
    old <- if (exists(".Random.seed", envir = globalenv())) get(".Random.seed", envir = globalenv())
    on.exit(if (!is.null(old)) assign(".Random.seed", old, envir = globalenv()), add = TRUE)
    set.seed(seed)
    p <- as.numeric(fit$par)
    log_ml <- -fit$nll + d / 2 * log(2 * pi) + as.numeric(determinant(V)$modulus) / 2
    o <- tryCatch(suppressWarnings(elgm_outer_is_check(fit$objective$fn, p, solve(V), S, rep(-Inf, d), rep(Inf, d), p, sqrt(diag(V)),
      log_ml, names(fit$par))), error = function(e) NULL)
    fit$objective$fn(fit$par)
  }
  if (is.null(o$pareto_k)) return(light_row(part, "grey", "the importance sampling check failed", nuts))
  if (identical(o$verdict, "inconclusive")) {
    return(light_row(part, "yellow", sprintf("the check is unreliable: k-hat %.2f above %.2f", o$pareto_k, o$k_threshold), nuts))
  }
  # 很多參數取最大差時，抽樣雜訊會被當成差異（45 個參數、200 抽：最大 SD 比 1.50），所以先扣掉同時 95% 的雜訊範圍
  noise <- stats::qnorm(1 - 0.025 / (2 * length(o$z_diff))) / sqrt(o$ess)
  z <- max(abs(o$z_diff))
  x <- max(z - noise, abs(o$sd_ratio - 1) - noise / sqrt(2))
  why <- sprintf("posterior means differ by up to %.2f SD, SDs by a factor of %.2f to %.2f (sampling noise up to %.2f SD)", z,
    min(o$sd_ratio), max(o$sd_ratio), noise)
  if (x <= tol[1L] && noise > tol[1L]) {
    return(light_row(part, "grey", paste0("too few draws to tell: ", why), sprintf("use S = %d", as.integer(ceiling(o$M * (noise / tol[1L])^2 / 100) * 100))))
  }
  light <- light_of(x, tol)
  light_row(part, light, why, if (light == "green") "" else nuts)
}

#' Status lights for a torch fit
#'
#' Collects the checks of the four approximations behind a fit in one table: the optimizer, the `integrate()` layer, the
#' Laplace approximation of the `laplace()` layer, and the normal approximation behind the SEs.
#'
#' The colours depend on how far the estimates would move, in SE units: green up to `tol[1]`, yellow up to `tol[2]`, red
#' beyond. A Pareto \eqn{\hat{k}} above its threshold means that the check cannot be trusted, not that the estimates are
#' wrong, so it gives yellow. Grey means not checked. Importance sampling cannot see a mode that it never draws from, so a
#' green light does not rule out several modes.
#'
#' @param fit A `jaba_torch_fit`.
#' @param level `"standard"` (default) adds the importance sampling check of the Laplace approximation to what the fit has
#'   computed already. `"quick"` computes nothing. `"full"` also measures how far the Laplace error moves the estimates
#'   (`2 * length(fit$par)` more checks, which can take longer than the fit) and, for `method = "map"`, checks the normal
#'   approximation.
#' @param tol Two thresholds in SE units.
#' @param S Number of draws of each importance sampling check.
#' @param seed Random seed of the checks.
#' @return A data frame of class `jaba_lights` with columns `part`, `light`, `why` and `advice`.
#' @export
jaba_lights <- function(fit, level = c("standard", "quick", "full"), tol = c(0.1, 0.3), S = 200L, seed = 20261213L) {
  level <- match.arg(level)
  stopifnot(inherits(fit, "jaba_torch_fit"), length(tol) == 2L, tol[1L] <= tol[2L])
  x <- rbind(light_optimizer(fit), light_integrate(fit, tol), light_laplace(fit, level, tol, S, seed), light_normal(fit, level, tol, S, seed))
  class(x) <- c("jaba_lights", "data.frame")
  x
}

#' @export
print.jaba_lights <- function(x, ...) {
  for (i in seq_len(nrow(x))) {
    cat(sprintf("%-7s %-21s %s\n", toupper(x$light[i]), x$part[i], x$why[i]))
    if (nzchar(x$advice[i])) cat(sprintf("%-29s -> %s\n", "", x$advice[i]))
  }
  invisible(x)
}
