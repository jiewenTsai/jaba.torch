source("common.R"); jaba::jaba_register(fun = list(sq_plus = function(x, c) x^2 + c)); sq_plus <- function(x, c) x^2 + c; a <- commandArgs(TRUE); k <- as.integer(a[1]); out <- a[2]; ids <- if (length(a) > 2) strsplit(a[3], ",")[[1]] else reg$id[seq_len(nrow(reg)) %% 6 == k]
rel <- \(a, b) max(abs(a - b) / pmax(1, abs(b)))
conv <- function(o, p) { f <- o$fn(p); if (!is.null(o$refresh_centers)) for (i in 1:8) { o$refresh_centers(p); f1 <- o$fn(p); if (!is.finite(f1) || abs(f1 - f) < 1e-11 * max(1, abs(f1))) { f <- f1; break }; f <- f1 }; f }
one <- function(id) {
  b <- build_prog(id); lay <- b$prog$meta$ir$layer$vars; kind <- paste(c("quad", "laplace", "enum")[c(length(lay$sr), length(lay$random), length(lay$marginalize)) > 0], collapse = "+")
  o0 <- jaba.torch:::objective_from_prog(b$prog); options(jaba.torch.sead = TRUE); o <- jaba.torch:::objective_from_prog(b$prog); options(jaba.torch.sead = FALSE)
  p1 <- as.numeric(o$par); p2 <- 1.01 * p1 + 0.01; r <- list(id = id, kind = if (nzchar(kind)) kind else "outer", backend = o$env$backend %||% "")
  tr <- \(e) tryCatch(suppressWarnings(e), error = \(e) { r$err <<- substr(gsub("\n", " ", conditionMessage(e)), 1, 120); NA_real_ })
  t0 <- system.time(v0 <- c(tr(conv(o0, p1)), tr(conv(o0, p2))))[[3]]; g0 <- { tr(conv(o0, p1)); tr(o0$gr(p1)) }
  t1 <- system.time({ fo <- if (is.null(o$env$sead_state)) \(p) conv(o, p) else o$fn; v <- c(tr(fo(p1)), tr(fo(p2))); if (is.null(o$env$sead_state)) tr(conv(o, p1)); g <- tr(o$gr(p1)) })[[3]]
  set.seed(1); d <- rnorm(length(p1)); d <- d / sqrt(sum(d^2)); fd <- \(ob, h) (tr(ob$fn(p1 + h * d)) - tr(ob$fn(p1 - h * d))) / (2 * h); fd4 <- \(ob, h) (4 * fd(ob, h) - fd(ob, 2 * h)) / 3
  D <- fd4(o, 1e-4); st <- o$env$sead_state
  data.frame(id = id, kind = r$kind, backend = r$backend, npar = length(p1), f = v0[1], rel_f1 = rel(v[1], v0[1]), rel_f2 = rel(v[2], v0[2]), fin0 = sum(is.finite(v0)), fin1 = sum(is.finite(v)),
    g_fd = rel(sum(g * d), D), g0_fd = rel(sum(g0 * d), D), engine = st$engine %||% "-", why = gsub("[\n,\"]", " ", substr(st$why %||% "", 1, 140)), miss = st$misses %||% 0L, err = r$err %||% "", sec = t1, sec0 = t0)
}
for (id in ids) { x <- tryCatch(one(id), error = \(e) data.frame(id = id, kind = "ERR", backend = "", npar = NA, f = NA, rel_f1 = NA, rel_f2 = NA, fin0 = NA, fin1 = NA, g_fd = NA, g0_fd = NA, engine = "", why = "", miss = NA, err = gsub("\n", " ", substr(conditionMessage(e), 1, 120)), sec = NA, sec0 = NA)); options(jaba.torch.sead = FALSE); write.table(x, out, append = file.exists(out), col.names = !file.exists(out), row.names = FALSE, sep = ","); gc() }
