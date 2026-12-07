# R torch 的特殊函數：有沒有、對哪個引數能微分、能不能取到三階（louis 的梯度要三階導數）
library(torch)
dt <- torch_float64()
leaf <- function(v) torch_tensor(v, dtype = dt, requires_grad = TRUE)
try_grad <- function(label, f, args, order = 1L) {
  res <- tryCatch({
    xs <- lapply(args, leaf)
    y <- do.call(f, xs)
    out <- character(0)
    gs <- autograd_grad(torch_sum(y), xs, create_graph = TRUE, allow_unused = TRUE)
    for (i in seq_along(xs)) {
      gi <- gs[[i]]
      s <- if (is_undefined_tensor(gi)) "unused" else sprintf("%.6g", as.numeric(gi))
      if (order >= 2 && !is_undefined_tensor(gi)) {
        g2 <- tryCatch(autograd_grad(torch_sum(gi), list(xs[[i]]), create_graph = TRUE)[[1]], error = function(e) e)
        s <- paste0(s, if (inherits(g2, "error")) " | d2 ERROR" else sprintf(" | d2 %.6g", as.numeric(g2)))
        if (order >= 3 && !inherits(g2, "error")) {
          g3 <- tryCatch(autograd_grad(torch_sum(g2), list(xs[[i]]))[[1]], error = function(e) e)
          s <- paste0(s, if (inherits(g3, "error")) " | d3 ERROR" else sprintf(" | d3 %.6g", as.numeric(g3)))
        }
      }
      out <- c(out, sprintf("arg%d: %s", i, s))
    }
    paste(out, collapse = "; ")
  }, error = function(e) paste("ERROR:", gsub("\n.*", "", conditionMessage(e))))
  cat(sprintf("%-34s %s\n", label, res))
}
cat("torch", as.character(packageVersion("torch")), "\n")
try_grad("igamma(a, x)  [P(a, x)]", torch_igamma, list(2, 1.5))
try_grad("igammac(a, x) [Q(a, x)]", torch_igammac, list(2, 1.5))
try_grad("lgamma(x) 3rd order", torch_lgamma, list(2.5), order = 3L)
try_grad("digamma(x) 2nd order", torch_digamma, list(2.5), order = 2L)
try_grad("special_ndtr(x) 3rd", torch_special_ndtr, list(0.3), order = 3L)
try_grad("special_log_ndtr(x) 3rd", torch_special_log_ndtr, list(-3), order = 3L)
try_grad("special_ndtri(p)", torch_special_ndtri, list(0.3))
try_grad("erfinv(x)", torch_erfinv, list(0.3))
try_grad("special_i0e(x) 2nd", torch_special_i0e, list(1.2), order = 2L)
try_grad("special_i1e(x) 2nd", torch_special_i1e, list(1.2), order = 2L)
try_grad("xlogy(x, y)", torch_xlogy, list(2, 3))
try_grad("special_xlog1py(x, y)", torch_special_xlog1py, list(2, 3))
try_grad("lbeta via lgamma 3rd", function(a) torch_lgamma(a) + torch_lgamma(a + 1) - torch_lgamma(2 * a + 1), list(1.7),
  order = 3L)
cat("betainc exists:", exists("torch_special_betainc"), " betaln:", exists("torch_special_betaln"),
  " zeta:", exists("torch_special_zeta"), " gammainc:", exists("torch_special_gammainc"),
  " polygamma:", exists("torch_polygamma"), "\n")
if (exists("torch_special_gammainc")) try_grad("special_gammainc(a, x)", torch_special_gammainc, list(2, 1.5))
try_grad("polygamma(1, x) 2nd", function(x) torch_polygamma(1, x), list(2.5), order = 2L)
try_grad("cholesky logdet 2nd", function(a) {
  m <- torch_stack(list(torch_stack(list(a, a * 0 + 0.3)), torch_stack(list(a * 0 + 0.3, a * 0 + 2))))
  torch_logdet(m)
}, list(1.5), order = 2L)
