# S2 prototype: run jaba's generated per-unit RTMB code under R torch (route a).
# The density lines of model$make_unit_f() are evaluated as they are, in an environment where
#   - the .d_* densities and vec_fun helpers are torch versions,
#   - Laplace variables (psi) are "jpsi" objects: `[` gathers from one flat psi tensor; in a unit line the
#     gathered values are expanded over the theta nodes, [n_t, N], and recorded (registry) so that the
#     per-(row, node) derivatives for the Louis Hessian come from autograd,
#   - the quadrature variable (theta) is a "jnode" object: `[` returns its node values [n_t, N],
#   - fixed (outer) variables are plain float64 tensors (at least 1-d).
# Nothing in the generated lines is rewritten; only the `.llu <- .llu + as.vector(.U %*% DENS)` wrapper
# is read: DENS is evaluated, the unit of each row is taken from .U.
library(torch)

dt64 <- torch_float64()
tt <- function(x) torch_tensor(x, dtype = dt64)
tl <- function(x) torch_tensor(as.integer(x), dtype = torch_long())
is_t <- function(v) inherits(v, "torch_tensor")
log2pi <- log(2 * pi)

# ---- torch densities and helpers (same names as jaba's vec_dist / vec_fun) ----
t_log <- function(v) if (is_t(v)) torch_log(v) else log(v)

# data argument x: the R value is read once per call site (cache by call counter), then a tensor is reused
data_tensor <- function(st, x, long = FALSE) {
  st$n_x <- st$n_x + 1L
  k <- st$n_x
  ca <- if (k <= length(st$xcache)) st$xcache[[k]]
  if (is.null(ca)) {
    ca <- if (long) tl(x) else tt(as.numeric(x))
    st$xcache[[k]] <- ca
  }
  ca
}

# log P(x) = z_x - log sum exp(z); z: list of [n_t, N] (or [N]) tensors
t_logit_pick <- function(st, x, z) {
  zz <- torch_stack(torch_broadcast_tensors(z), dim = -1L)
  lse <- torch_logsumexp(zz, dim = -1L)
  xi <- data_tensor(st, x, long = TRUE)
  shp <- zz$shape
  idx <- xi$view(c(rep(1L, length(shp) - 2L), shp[length(shp) - 1L], 1L))$expand(c(shp[-length(shp)], 1L))
  torch_gather(zz, -1L, idx)$squeeze(-1L) - lse
}

t_pcm_core <- function(st, x, eta, discs, cuts) {
  z <- list(eta * 0)
  for (k in seq_along(cuts)) z[[k + 1]] <- z[[k]] + discs[[k]] * (eta - cuts[[k]])
  t_logit_pick(st, x, z)
}

make_t_dist <- function(st) {
  list(
    dnorm = function(x, mean, sd) {
      if (!is_t(x)) x <- data_tensor(st, x)
      -0.5 * ((x - mean) / sd)^2 - t_log(sd) - 0.5 * log2pi
    },
    # RTMB::dbinom_robust(x, 1, eta, log = TRUE) = x eta - log(1 + exp(eta))
    dbern_logit = function(x, size = 1, eta) {
      xv <- data_tensor(st, x)
      xv * eta - nnf_softplus(eta)
    },
    dtppcm_cols = function(x, eta, ...) {
      a <- list(...)
      h <- length(a) / 2
      t_pcm_core(st, x, eta, a[h + seq_len(h)], a[seq_len(h)])
    },
    dpcm_cols = function(x, eta, disc, ...) {
      cuts <- list(...)
      t_pcm_core(st, x, eta, rep(list(disc), length(cuts)), cuts)
    },
    dcatlogit_cols = function(x, ...) t_logit_pick(st, x, list(...)),
    # ordered logit, all in log scale; categories selected by gather instead of which()/`[<-`
    dordlogit_cols = function(x, eta, ...) {
      cuts <- list(...)
      k_max <- length(cuts) + 1
      sp <- function(v) nnf_softplus(v)
      lp <- vector("list", k_max)
      lp[[1]] <- -sp(-(cuts[[1]] - eta))
      lp[[k_max]] <- -sp(cuts[[k_max - 1]] - eta)
      for (k in seq_len(k_max)[-c(1, k_max)]) {
        a <- cuts[[k]] - eta
        b <- cuts[[k - 1]] - eta
        # log(exp(a) - exp(b)) = a + log(1 - exp(b - a))
        lp[[k]] <- a + torch_log(-torch_expm1(b - a)) - sp(a) - sp(b)
      }
      zz <- torch_stack(torch_broadcast_tensors(lp), dim = -1L)
      xi <- data_tensor(st, x, long = TRUE)
      shp <- zz$shape
      idx <- xi$view(c(rep(1L, length(shp) - 2L), shp[length(shp) - 1L], 1L))$expand(c(shp[-length(shp)], 1L))
      torch_gather(zz, -1L, idx)$squeeze(-1L)
    }
  )
}
t_fun <- list(
  ilogit = function(x) torch_sigmoid(x),
  expit = function(x) torch_sigmoid(x),
  pow = function(a, b) a^b
)

# ---- variable objects ----
`[.jpsi` <- function(x, i, j) {
  st <- x$st
  st$n_g <- st$n_g + 1L
  k <- st$n_g
  ca <- if (k <= length(st$gcache)) st$gcache[[k]]
  if (is.null(ca)) {
    lin <- if (!missing(j)) (as.integer(j) - 1L) * x$dim[1] + as.integer(i)
      else if (is.matrix(i)) (i[, 2] - 1L) * x$dim[1] + i[, 1] else as.integer(i)
    pos <- x$pos[lin]
    if (length(pos) == 1 && st$n_rows > 1) pos <- rep(pos, st$n_rows)
    if (length(pos) != st$n_rows) stop("jaba_torch: a gather of ", x$name, " is not row-aligned")
    ca <- list(pos = pos, pos_t = tl(pos), n = length(pos), line = st$line)
    st$gcache[[k]] <- ca
  }
  v <- st$psi$index_select(1L, ca$pos_t)
  if (st$mode == "unit") v <- v$unsqueeze(1L)$expand(c(st$n_t, ca$n))
  st$reg[[length(st$reg) + 1L]] <- v
  st$reg_k <- c(st$reg_k, k)
  v
}
`[.jnode` <- function(x, i) {
  st <- x$st
  st$n_u <- st$n_u + 1L
  k <- st$n_u
  ca <- if (k <= length(st$ucache)) st$ucache[[k]]
  if (is.null(ca)) {
    ca <- tl(x$row[as.integer(i)])
    st$ucache[[k]] <- ca
  }
  st$u_t$index_select(2L, ca)
}
# fixed (outer) arrays indexed with cbind(i, j) or [i, j]: R torch has no matrix indexing, so gather from
# the flattened tensor (column-major linear index, as in R)
`[.jphi` <- function(x, i, j) {
  st <- x$st
  st$n_f <- st$n_f + 1L
  k <- st$n_f
  ca <- if (k <= length(st$fcache)) st$fcache[[k]]
  if (is.null(ca)) {
    lin <- if (!missing(j)) (as.integer(j) - 1L) * x$dim[1] + as.integer(i)
      else if (is.matrix(i)) (i[, 2] - 1L) * x$dim[1] + i[, 1] else as.integer(i)
    ca <- tl(lin)
    st$fcache[[k]] <- ca
  }
  st$phi_flat[[x$name]]$index_select(1L, ca)
}
registerS3method("[", "jpsi", `[.jpsi`)
registerS3method("[", "jnode", `[.jnode`)
registerS3method("[", "jphi", `[.jphi`)

# ---- prepare: read the generated unit function, classify its lines ----
jt_prepare <- function(model) {
  lay <- model$layers
  stopifnot(length(lay$sr) == 1)
  ul <- sr_unit_info(model)$ul
  n_unit <- ul$n_unit
  fu <- model$make_unit_f(ul$unit_gid, n_unit)
  ue <- environment(fu)
  stmts <- as.list(body(fu))[-1]
  is_llu <- vapply(stmts, \(s) is.call(s) && identical(s[[1]], as.name("<-")) &&
    identical(s[[2]], as.name(".llu")) && is.call(s[[3]]) && length(s[[3]]) == 3, logical(1))
  lines <- lapply(stmts[is_llu], \(s) {
    agg <- s[[3]][[3]] # as.vector(.U %*% DENS)
    mm <- agg[[2]]
    stopifnot(identical(agg[[1]], as.name("as.vector")), identical(mm[[1]], as.name("%*%")))
    u_mat <- get(as.character(mm[[2]]), envir = ue)
    unit <- u_mat@i + 1L # one non-zero per column (row of the line)
    glob <- all(unit == n_unit + 1L)
    list(dens = mm[[3]], unit = unit, glob = glob, n = length(unit), u_name = as.character(mm[[2]]))
  })
  # other statements (row loops, censoring, marginalization) are not handled
  other <- stmts[!is_llu]
  other_txt <- vapply(other, \(s) paste(deparse(s, width.cutoff = 500), collapse = " "), character(1))
  skip <- grepl("^(\\.ll|\\.jac|\\.llu) <- (0|numeric)|RTMB::AD\\(\\.init|^\\.tr <- \\.tr_|<- \\.tr\\$x$|\\.jac \\+ \\.tr\\$jac|\\.put_random|^\\.llu$",
    other_txt)
  if (any(!skip)) stop("jaba_torch: statements not handled:\n", paste(other_txt[!skip], collapse = "\n"))
  tr <- model$ir$layer$transform
  kinds <- vapply(tr, \(x) x$kind, character(1))
  if (any(kinds != "identity")) stop("jaba_torch: only identity transforms in this prototype: ", paste(kinds, collapse = ", "))
  list(model = model, ue = ue, lines = lines, ul = ul, n_unit = n_unit)
}

# psi layout: Laplace variables in model order; pos[[v]] maps linear index of v -> psi position
jt_layout <- function(prep) {
  model <- prep$model
  rnd <- model$layers$random
  idx <- model$idx
  off <- 0L
  info <- list()
  for (v in rnd) {
    val <- model$ir$values[[v]]
    dm <- if (is.null(dim(val))) length(val) else dim(val)
    pos <- rep(NA_integer_, prod(dm))
    pos[idx[[v]]] <- off + seq_along(idx[[v]])
    info[[v]] <- list(name = v, dim = dm, pos = pos)
    off <- off + length(idx[[v]])
  }
  list(rnd = rnd, info = info, k = off)
}

# state + evaluator. u_mat: [n_elem, n_t] node values of the sr variable (rows in idx order)
jt_evaluator <- function(prep, u_mat) {
  model <- prep$model
  sr <- model$layers$sr
  lay <- jt_layout(prep)
  st <- new.env()
  st$n_t <- ncol(u_mat)
  st$u_t <- tt(t(u_mat))
  st$gcache <- list()
  st$ucache <- list()
  st$xcache <- list()
  st$fcache <- list()
  env <- new.env(parent = prep$ue)
  tdist <- make_t_dist(st)
  for (nm in names(tdist)) assign(paste0(".d_", nm), tdist[[nm]], envir = env)
  for (nm in names(t_fun)) assign(nm, t_fun[[nm]], envir = env)
  for (v in lay$rnd) assign(v, structure(c(lay$info[[v]], list(st = st)), class = "jpsi"), envir = env)
  sr_val <- model$ir$values[[sr]]
  row <- rep(NA_integer_, length(sr_val))
  row[model$idx[[sr]]] <- seq_along(model$idx[[sr]])
  assign(sr, structure(list(row = row, st = st), class = "jnode"), envir = env)
  lines <- prep$lines
  n_unit <- prep$n_unit
  unit_t <- lapply(lines, \(l) tl(pmin(l$unit, n_unit)))
  # meta built on the first evaluation: which registry entries belong to which line, slot within line
  meta <- NULL
  eval_model <- function(psi, ph) {
    st$psi <- psi
    st$n_g <- 0L
    st$n_u <- 0L
    st$n_x <- 0L
    st$reg <- list()
    st$reg_k <- integer(0)
    st$n_f <- 0L
    st$phi_flat <- list()
    for (nm in names(ph)) {
      dm <- dim(model$ir$values[[nm]])
      if (length(dm) >= 2) {
        st$phi_flat[[nm]] <- ph[[nm]]
        assign(nm, structure(list(name = nm, dim = dm, st = st), class = "jphi"), envir = env)
      } else {
        assign(nm, ph[[nm]], envir = env)
      }
    }
    ll_tn <- NULL
    glob <- NULL
    for (li in seq_along(lines)) {
      l <- lines[[li]]
      st$line <- li
      st$n_rows <- l$n
      st$mode <- if (l$glob) "glob" else "unit"
          dens <- eval(l$dens, env)
      if (l$glob) {
        s <- torch_sum(dens)
        glob <- if (is.null(glob)) s else glob + s
      } else {
        if (dens$dim() == 1) dens <- dens$unsqueeze(1L)$expand(c(st$n_t, l$n))
        part <- torch_zeros(c(st$n_t, n_unit), dtype = dt64)$index_add(2L, unit_t[[li]], dens)
        ll_tn <- if (is.null(ll_tn)) part else ll_tn + part
      }
    }
    if (is.null(meta)) {
      ln <- vapply(st$reg_k, \(k) st$gcache[[k]]$line, integer(1))
      slot <- ave(seq_along(ln), ln, FUN = seq_along)
      meta <<- list(line = ln, slot = slot, pos = lapply(st$reg_k, \(k) st$gcache[[k]]$pos))
    }
    list(ll_pt = ll_tn$t(), glob = glob %||% tt(0), reg = st$reg)
  }
  list(eval = eval_model, st = st, lay = lay, lines = lines, unit_t = unit_t, meta = function() meta)
}
