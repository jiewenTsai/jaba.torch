# louis objective in R torch with the row function generated from jaba's model code (jaba_torch.R).
# Same algorithm as louis_torch.R (Newton with the Louis Hessian, Laplace with log det of the Louis Hessian,
# adjoint gradient with the cross term); the hand-written rows_ll/obj_j/h_louis are replaced by generic
# versions that read the registry of gathered Laplace values.
# Usage: Rscript louis_auto.R <case> <tag> <threads>
#   case = tppcm: data/centre from research/jax (r_head.R model); case = 2pl: from s2/m2 (m2_head.R model)
args <- commandArgs(trailingOnly = TRUE)
case <- if (length(args) > 0) args[1] else "tppcm"
tag <- if (length(args) > 1) args[2] else "run"
n_threads <- if (length(args) > 2) as.integer(args[3]) else 1L
s2_dir <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/s2"
Sys.setenv(JABA_SRC = "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/snap")
if (case == "tppcm") {
  source("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/jax/r_head.R")
  model_def <- tppcm_random
  in_dir <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/jax"
} else {
  Sys.setenv(M2 = case)
  source(file.path(s2_dir, "m2_head.R"))
  in_dir <- file.path(s2_dir, if (case == "2pl") "m2" else "m3")
}
source(file.path(s2_dir, "jaba_torch.R"))
torch_set_num_threads(n_threads)

dat_csv <- read.csv(file.path(in_dir, "data.csv"))
stopifnot(all(dat_csv$y == dat$y), all(dat_csv$person == dat$person), all(dat_csv$item == dat$item))
cen <- read.csv(file.path(in_dir, "centre.csv"))
gh <- read.csv(file.path(in_dir, "gh.csv"))
ref <- read.csv(file.path(in_dir, "r_ref.csv"))
psi_p0 <- read.csv(file.path(in_dir, "psi_p0.csv"))

t_build <- proc.time()[[3]]
model <- jaba(model_def, dat)
prep <- jt_prepare(model)
u_mat <- cen$mode + outer(1 / sqrt(cen$h), gh$nodes)
E <- jt_evaluator(prep, u_mat)
sec_build <- proc.time()[[3]] - t_build

n_p <- prep$n_unit
n_t <- nrow(gh)
n_k <- E$lay$k
log_c <- log(gh$weights) - dnorm(gh$nodes, log = TRUE)
d <- list(
  base_pt = tt(matrix(log_c, n_p, n_t, byrow = TRUE)),
  log_det_u = tt(-0.5 * log(cen$h))
)
par_names <- names(model$obj$par)
fixed_vars <- unique(par_names)

# scatter indices, built once from the registry layout (first evaluation)
sc <- NULL
make_scatter <- function() {
  m <- E$meta()
  lines <- E$lines
  per_line <- lapply(seq_along(lines), \(li) {
    ent <- which(m$line == li)
    if (length(ent) == 0) return(NULL)
    ent <- ent[order(m$slot[ent])]
    pos <- m$pos[ent]
    cc <- length(ent)
    b_idx <- unlist(lapply(seq_len(cc), \(c1) unlist(lapply(seq_len(cc), \(c2) (pos[[c1]] - 1L) * n_k + pos[[c2]]))))
    out <- list(ent = ent, glob = lines[[li]]$glob, b_idx = tl(b_idx))
    if (!lines[[li]]$glob) {
      unit <- lines[[li]]$unit
      out$d_idx <- tl(unlist(lapply(seq_len(cc), \(c1) (unit - 1L) * n_k + pos[[c1]])))
      out$unit_t <- E$unit_t[[li]]
      out$n <- lines[[li]]$n
    }
    out
  })
  list(m = m, lines = Filter(Negate(is.null), per_line), n_pass = max(m$slot))
}

undef0 <- function(g, ref_t) if (is_undefined_tensor(g)) torch_zeros_like(ref_t) else g

obj_j <- function(psi, ph) {
  ev <- E$eval(psi, ph)
  loglik <- torch_sum(d$log_det_u + torch_logsumexp(ev$ll_pt + d$base_pt, dim = 2L))
  -loglik - ev$glob
}

# Louis Hessian; graph = TRUE keeps the graph for a later derivative (third order)
h_louis <- function(psi, ph, graph) {
  ev <- E$eval(psi, ph)
  if (is.null(sc)) sc <<- make_scatter()
  m <- sc$m
  reg <- ev$reg
  a_pt <- ev$ll_pt + d$base_pt
  pi_pt <- nnf_softmax(a_pt, dim = 2L)
  g <- autograd_grad(torch_sum(ev$ll_pt) + ev$glob, reg, create_graph = TRUE)
  # Hessian columns by slot: pass cc differentiates the sum of the slot-cc gradients of every line
  s_cols <- vector("list", sc$n_pass)
  for (cc in seq_len(sc$n_pass)) {
    sel <- which(m$slot == cc)
    inp <- which(m$line %in% unique(m$line[sel]))
    out <- Reduce(`+`, lapply(sel, \(e) torch_sum(g[[e]])))
    hv <- autograd_grad(out, reg[inp], create_graph = graph, retain_graph = TRUE, allow_unused = TRUE)
    col <- vector("list", length(reg))
    for (q in seq_along(inp)) col[[inp[q]]] <- undef0(hv[[q]], reg[[inp[q]]])
    s_cols[[cc]] <- col
  }
  pi_tn <- pi_pt$t()
  bb <- torch_zeros(n_k * n_k, dtype = dt64)
  dd <- torch_zeros(c(n_p * n_k, n_t), dtype = dt64)
  for (pl in sc$lines) {
    ent <- pl$ent
    cc <- length(ent)
    s_l <- torch_stack(lapply(seq_len(cc), \(c1) torch_stack(lapply(ent, \(e) s_cols[[c1]][[e]]), dim = 1L)), dim = 1L)
    if (pl$glob) {
      bb <- bb$index_add(1L, pl$b_idx, s_l$reshape(-1L))
    } else {
      w <- pi_tn$index_select(2L, pl$unit_t)
      bb <- bb$index_add(1L, pl$b_idx, torch_einsum("cdtn,tn->cdn", list(s_l, w))$reshape(-1L))
      d_l <- torch_stack(g[ent], dim = 1L)$permute(c(1L, 3L, 2L))$reshape(c(cc * pl$n, n_t))
      dd <- dd$index_add(1L, pl$d_idx, d_l)
    }
  }
  b_mat <- bb$view(c(n_k, n_k))
  d_full <- dd$view(c(n_p, n_k, n_t))
  g_bar <- torch_einsum("pt,pkt->pk", list(pi_pt, d_full))
  d_c <- d_full - g_bar$unsqueeze(3L)
  d_mat <- d_c$permute(c(1L, 3L, 2L))$reshape(c(n_p * n_t, n_k))
  w <- pi_pt$reshape(c(n_p * n_t, 1L))
  c_mat <- torch_matmul((d_mat * w)$t(), d_mat)
  hh <- -b_mat - c_mat
  (hh + hh$t()) / 2
}

log_det_chol <- function(hh) torch_sum(2 * torch_log(torch_diagonal(linalg_cholesky(hh))))

phi_t <- function(p, grad = FALSE) {
  lapply(setNames(fixed_vars, fixed_vars), \(v) tt(unname(p[par_names == v]))$requires_grad_(grad))
}
psi_t <- function(psi) tt(psi)$requires_grad_(TRUE)

newton <- function(psi, p, tol = 1e-8, max_it = 50L) {
  ph <- phi_t(p)
  it <- 0L
  repeat {
    ps <- psi_t(psi)
    j <- obj_j(ps, ph)
    g <- as.numeric(autograd_grad(j, list(ps))[[1]])
    if (max(abs(g)) < tol || it >= max_it) break
    hh <- as.matrix(h_louis(ps, ph, graph = FALSE)$detach())
    psi <- psi - solve(hh, g)
    it <- it + 1L
  }
  list(psi = psi, it = it)
}

fn_gr <- function(psi0, p) {
  nt <- newton(psi0, p)
  ph <- phi_t(p, grad = TRUE)
  ps <- psi_t(nt$psi)
  hh <- h_louis(ps, ph, graph = TRUE)
  j <- obj_j(ps, ph)
  l_val <- j + log_det_chol(hh) * tt(0.5)
  f <- as.numeric(l_val) - n_k / 2 * log2pi
  gl <- autograd_grad(l_val, c(list(ps), unname(ph)), allow_unused = TRUE)
  l_psi <- gl[[1]]
  v <- linalg_solve(hh$detach(), l_psi$detach())
  # second evaluation of J for the cross term, with fresh leaves
  ph2 <- phi_t(p, grad = TRUE)
  ps2 <- psi_t(nt$psi)
  j2 <- obj_j(ps2, ph2)
  g2 <- autograd_grad(j2, list(ps2), create_graph = TRUE)
  cr <- autograd_grad(torch_sum(g2[[1]] * v), unname(ph2), allow_unused = TRUE)
  l_phi <- unlist(lapply(seq_along(ph), \(q) as.numeric(undef0(gl[[q + 1]], ph[[q]]))))
  c_phi <- unlist(lapply(seq_along(ph), \(q) as.numeric(undef0(cr[[q]], ph2[[q]]))))
  list(f = f, gr = l_phi - c_phi, psi = nt$psi, it = nt$it)
}

fn_only <- function(psi0, p) {
  nt <- newton(psi0, p)
  ph <- phi_t(p)
  ps <- psi_t(nt$psi)
  hh <- h_louis(ps, ph, graph = FALSE)$detach()
  j <- as.numeric(obj_j(ps, ph))
  ld <- as.numeric(log_det_chol(hh))
  list(f = j + 0.5 * ld - n_k / 2 * log2pi, j = j, ld = ld, psi = nt$psi, it = nt$it)
}

out <- list(tag = tag, case = case, torch = as.character(packageVersion("torch")), threads = n_threads,
  sec_build = sec_build, n_k = n_k, lines = vapply(E$lines, \(l) sprintf("%s:%s:%d", l$u_name,
    if (l$glob) "glob" else "unit", l$n), character(1)))
p_hat <- ref$p[ref$point == "p0"]
names(p_hat) <- par_names
psi0 <- unlist(lapply(E$lay$rnd, \(v) psi_p0[[v]]), use.names = FALSE)
t0 <- proc.time()[[3]]
first_fn <- fn_only(psi0, p_hat)
out$first_fn_only_s <- proc.time()[[3]] - t0
out$registry <- table(line = sc$m$line, slot = sc$m$slot)
r0 <- ref[ref$point == "p0", ]
out$check_p0 <- c(j_torch = first_fn$j, j_R = r0$J[1], ld_torch = first_fn$ld, ld_R = r0$logdet[1])
for (lab in c("p0", "p1")) {
  p <- if (lab == "p0") p_hat else p_hat + 0.05
  r <- fn_gr(psi0, p)
  rr <- ref[ref$point == lab, ]
  out[[paste0("val_", lab)]] <- c(
    fn_rel = abs(r$f - rr$fn[1]) / abs(rr$fn[1]),
    gr_rel_max = max(abs(r$gr - rr$gr)) / max(max(abs(rr$gr)), 1e-12),
    gr_abs_max = max(abs(r$gr - rr$gr)), newton_it = r$it
  )
}
psi_prev <- fn_gr(psi0, p_hat)$psi
times <- numeric(5)
its <- integer(5)
for (k in 1:5) {
  t0 <- proc.time()[[3]]
  r <- fn_gr(psi_prev, p_hat + 0.01 * k)
  times[k] <- proc.time()[[3]] - t0
  psi_prev <- r$psi
  its[k] <- r$it
}
out$fresh_fn_gr_s <- times
out$fresh_fn_gr_median_s <- median(times)
out$fresh_newton_it <- its
times <- numeric(5)
for (k in 1:5) {
  t0 <- proc.time()[[3]]
  r <- fn_only(psi_prev, p_hat - 0.01 * k)
  times[k] <- proc.time()[[3]] - t0
  psi_prev <- r$psi
}
out$fresh_fn_only_s <- times
out$fresh_fn_only_median_s <- median(times)
str(out)
saveRDS(out, file.path(s2_dir, sprintf("auto_%s_%s.rds", case, tag)))
