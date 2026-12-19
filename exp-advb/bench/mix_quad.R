# 混合 + 求積：被積函數本身是混合（一個眾數，欄位 mix）對每個類別各自求積（現有套件 pkg、新引擎 new）
# 用法（在 exp-advb 資料夾）：Rscript bench/mix_quad.R
# 模式：成長混合（同 golden g160 的形狀，但用自適應求積）。sep 是兩個類別截距的距離，越大後驗越可能雙峰
S <- "<scratch>/os/"
.libPaths(c(paste0(S, "lib41"), paste0(S, "lib37"), .libPaths()))
suppressMessages({
  library(jaba)
  library(jaba.torch)
})
for (f in c("engine", "psi", "post", "tape", "cpp", "flow", "gen")) source(sprintf("R/%s.R", f))
torch_set_num_threads(1L)
options(jaba.torch.sead = TRUE, jaba.torch.sead_threads = 1L)
model <- jaba({
  w ~ dirichlet(rep(1, 2))
  b0 ~ normal(0, 5, dim = 2)
  b1 ~ normal(0, 5, dim = 2)
  tau ~ half_normal(2)
  sigma ~ half_normal(2)
  cls ~ enumerate(categorical(w, dim = n))
  u ~ quadrature(normal(0, 1, dim = n))
  y ~ normal(b0[cls[person]] + tau * u[person] + b1[cls[person]] * time, sigma)
})
n <- 200L
nt <- 4L
res <- list()
for (sep in c(1, 3, 6)) {
  set.seed(160L)
  person <- rep(seq_len(n), nt)
  time <- rep(0:(nt - 1L), each = n)
  cl <- sample.int(2L, n, replace = TRUE)
  y <- c(0, sep)[cl[person]] + 0.7 * rnorm(n)[person] + c(0, -0.3)[cl[person]] * time + 0.5 * rnorm(n * nt)
  dat <- list(y = y, person = person, time = time, n = n)
  inits <- list(b0 = c(0, sep), b1 = c(0, -0.3), tau = 0.7, sigma = 0.5, w = c(0.5, 0.5))
  val <- function(points) {
    prog <- jaba.torch:::jaba_torch_program(model, dat, inits = inits, bayes = FALSE)
    prog$meta$unit_cache <- new.env(parent = emptyenv())
    g <- advb_from_jaba(prog, points = points)
    if (!advb_gen_ok(g)) stop(attr(g, "why"))
    o <- suppressWarnings(suppressMessages(jaba.torch:::objective_from_prog(prog, points = points)))
    nodes <- advb_nodes(g$d, "mml", points = points)
    eng <- advb_engine_cpp(g$lj, g$data, g$d, nodes, g$par, psi = g$psi, prior = g$prior)
    # 把類別的和放進被積函數：一個函數，一個眾數
    lj_mix <- function(par, u, dat) torch_stack(lapply(g$lj, \(f) f(par, u, dat)), dim = 3L)$logsumexp(3L)
    emix <- advb_engine_cpp(lj_mix, g$data, g$d, nodes, g$par, psi = g$psi, prior = g$prior)
    set.seed(5L)
    p <- unname(o$par) + rnorm(length(o$par), 0, 0.05)
    c(pkg = suppressWarnings(o$fn(p)), new = eng$eval(advb_unpack(p, g$par), grad = FALSE)$f, mix = emix$eval(advb_unpack(p, g$par), grad = FALSE)$f)
  }
  ref <- val(61L)
  for (pt in c(7L, 9L, 15L, 31L)) {
    v <- val(pt)
    res[[length(res) + 1L]] <- data.frame(sep = sep, points = pt, ref_pkg = ref[["pkg"]], ref_new = ref[["new"]], err_pkg = v[["pkg"]] - ref[["pkg"]], err_new = v[["new"]] - ref[["pkg"]], err_mix = v[["mix"]] - ref[["pkg"]])
    print(res[[length(res)]], digits = 10)
  }
}
saveRDS(do.call(rbind, res), "out/mix_quad.rds")
