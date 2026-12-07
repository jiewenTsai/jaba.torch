# Structure probe: pattern of the Laplace layer's inner Hessian after the SR (quadrature/grid) layer is integrated.
# Source after pkgload::load_all(snap). Uses jaba internals: eng_* (engine_tmb.R), sr_unit_info (casewise.R).
suppressMessages(library(Matrix))

# structural pattern (symmetric, logical) of a TMB sparse Hessian; explicit zeros count as structural nonzeros
pattern_of <- function(h) {
  h <- methods::as(h, "CsparseMatrix")
  tp <- methods::as(h, "TsparseMatrix")
  n <- nrow(h)
  i <- c(tp@i, tp@j) + 1L
  j <- c(tp@j, tp@i) + 1L
  Matrix::sparseMatrix(i = c(i, seq_len(n)), j = c(j, seq_len(n)), x = TRUE, dims = c(n, n))
}

# connected components of a symmetric pattern (igraph)
comp_of <- function(p) {
  if (nrow(p) == 0) return(integer(0))
  g <- igraph::graph_from_adjacency_matrix(p, mode = "undirected", diag = FALSE)
  igraph::components(g)$membership
}

# fill: nnz(L) of a sparse Cholesky with AMD (Matrix::Cholesky perm = TRUE) and natural order, on an SPD surrogate
fill_of <- function(p) {
  n <- nrow(p)
  if (n == 0) return(c(nnz_tril = 0, nnz_L_amd = 0, nnz_L_nat = 0))
  a <- methods::as(p, "dMatrix") * 1
  a <- (a != 0) * 1
  deg <- Matrix::rowSums(a)
  a <- a * 0.1
  diag(a) <- deg + 1
  a <- Matrix::forceSymmetric(methods::as(a, "CsparseMatrix"))
  nnz_tril <- (Matrix::nnzero(p) + n) / 2
  l_amd <- tryCatch(Matrix::nnzero(methods::as(Matrix::Cholesky(a, perm = TRUE, LDL = FALSE, super = FALSE),
    "CsparseMatrix")), error = function(e) NA_real_)
  l_nat <- tryCatch(Matrix::nnzero(methods::as(Matrix::Cholesky(a, perm = FALSE, LDL = FALSE, super = FALSE),
    "CsparseMatrix")), error = function(e) NA_real_)
  c(nnz_tril = nnz_tril, nnz_L_amd = l_amd, nnz_L_nat = l_nat)
}

# greedy separator: repeatedly delete the highest-degree node of every component larger than max_block, until all
# components are <= max_block. n_sep small = arrowhead (block-diagonal + small border); NA when > max_sep
sep_of <- function(p, max_block = 20, max_sep = 500) {
  g <- igraph::graph_from_adjacency_matrix(p, mode = "undirected", diag = FALSE)
  alive <- rep(TRUE, nrow(p))
  n_sep <- 0L
  repeat {
    ids <- which(alive)
    sub <- igraph::induced_subgraph(g, ids)
    cm <- igraph::components(sub)
    big <- which(cm$csize > max_block)
    if (length(big) == 0) break
    if (n_sep > max_sep) return(NA_integer_)
    deg <- igraph::degree(sub)
    for (b in big) {
      v <- which(cm$membership == b)
      alive[ids[v[which.max(deg[v])]]] <- FALSE
      n_sep <- n_sep + 1L
    }
  }
  n_sep
}

# main probe. Returns a one-row data.frame
probe_model <- function(model) {
  lay <- model$layers
  obj <- model$obj
  rnd_vars <- lay$random
  sr <- lay$sr
  out <- list(laplace_vars = paste(rnd_vars, collapse = ";"), sr_vars = paste(sr, collapse = ";"),
    marg_vars = paste(lay$marginalize, collapse = ";"), fixed_vars = paste(utils::head(lay$fixed, 12), collapse = ";"),
    sr_adaptive = if (is.null(model$sr_adaptive)) NA_real_ else as.numeric(model$sr_adaptive),
    bayes = isTRUE(model$bayes), n_outer = length(obj$par))
  if (length(rnd_vars) == 0) {
    return(c(out, list(n_lap = 0L, n_sr = NA_integer_, path = "none", n_comp = 0L, max_block = 0L, block_sizes = "",
      nnz = 0, density_max = NA_real_, nnz_tril = 0, nnz_L_amd = 0, nnz_L_nat = 0, n_sep = 0L,
      lap_elem = "")))
  }
  full <- eng_full_par(obj)
  rnd <- eng_random_index(obj)
  rnd_names <- names(full)[rnd]
  h <- eng_inner_hessian(obj, full)
  if (nrow(h) != length(rnd)) stop("probe: Hessian has ", nrow(h), " rows, random has ", length(rnd))
  p_all <- pattern_of(h)
  b_pos <- which(rnd_names %in% rnd_vars)
  s_pos <- unlist(lapply(sr, \(v) which(rnd_names == v)))
  if (length(s_pos) > 0) {
    # SR is in the Laplace tape (adaptive build): Schur pattern with SR elements collapsed to their units
    path <- "schur_units"
    info <- sr_unit_info(model)
    eu <- info$ul$elem_unit
    if (length(eu) != length(s_pos)) {
      path <- "schur_elems"
      eu <- seq_along(s_pos)
    }
    a_sb <- p_all[s_pos, b_pos, drop = FALSE] * 1
    n_u <- max(eu)
    collapse <- Matrix::sparseMatrix(i = eu, j = seq_along(eu), x = 1, dims = c(n_u, length(eu)))
    a_ub <- (collapse %*% a_sb) != 0
    p <- (p_all[b_pos, b_pos, drop = FALSE] | (Matrix::crossprod(a_ub * 1) != 0))
    p <- methods::as(p, "CsparseMatrix")
  } else {
    # no SR variable left in the random vector: fixed-grid SR is already integrated in the tape (or no SR)
    path <- if (length(sr) > 0) "tmb_sr_tape" else "laplace_only"
    p <- p_all[b_pos, b_pos, drop = FALSE]
  }
  k <- nrow(p)
  m <- comp_of(p)
  sz <- tabulate(m)
  big <- which.max(sz)
  pb <- p[m == big, m == big, drop = FALSE]
  dens <- Matrix::nnzero(pb) / sz[big]^2
  fl <- fill_of(p)
  n_sep <- if (sz[big] > 20) sep_of(p) else 0L
  tsz <- table(sz)
  bs <- paste(rev(paste0(names(tsz), "x", as.integer(tsz))), collapse = ",")
  le <- table(rnd_names[b_pos])
  c(out, list(n_lap = k, n_sr = length(s_pos), path = path, n_comp = length(sz), max_block = max(sz),
    block_sizes = bs, nnz = Matrix::nnzero(p), density_max = dens, nnz_tril = fl[["nnz_tril"]],
    nnz_L_amd = fl[["nnz_L_amd"]], nnz_L_nat = fl[["nnz_L_nat"]], n_sep = n_sep,
    lap_elem = paste(names(le), as.integer(le), sep = ":", collapse = ";")))
}

# class from the probe (size at the built data). Structural judgement is added later by hand.
# C2s = sparse component of 21..500 elements that is neither dense nor arrowhead (needs review)
class_of <- function(r) {
  if (r$n_lap == 0) return("C0")
  if (r$max_block <= 20) return("C1")
  arrow <- !is.na(r$n_sep) && r$n_sep <= 20
  if (r$max_block <= 500) {
    if (r$density_max > 0.5 || arrow) return("C2")
    return("C2s")
  }
  if (arrow) return("C2")
  if (r$density_max > 0.5) return("C2big")
  "C3"
}
