# newton_dir() 的阻尼退路（TD09）：逐元素 12 次都失敗時退回共同尺度 max|H_ii|。
# 反例：H = [[1e6, 1e6], [1e6, 1]]，不正定（最小特徵值約 −1e6），對角一大一小、非對角大。
#   逐元素：H + τ diag(1e6, 1) 正定要 (1 + τ)² > 1e6，τ ≥ 1e3，但 12 次最大只到 τ = 1e2 → 失敗。
#   共同尺度：H + τ 1e6 I 在 τ = 1 就正定 → 成功。
# 另一個例子（SD 在下界的型態）：逐元素一次就成功，不會用到退路
Sys.setenv(NP = "400", NI = "10")
source("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/jax/r_head.R")
source("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/jaba_torch/jt_load.R")
torch_set_num_threads(1)
model <- jaba(tppcm_random, dat)
o <- jt_adaptive_obj(model, model$obj$par, 10, 4)
nd <- environment(o$fn)$newton_dir
environment(nd) <- list2env(list(k = 2L), parent = environment(nd))
check <- function(label, cond) {
  cat(sprintf("%-62s %s\n", label, if (isTRUE(cond)) "PASS" else "FAIL"))
  isTRUE(cond)
}
h1 <- matrix(c(1e6, 1e6, 1e6, 1), 2)
g1 <- c(1, 1)
cat("eigen(H1):", signif(eigen(h1)$values, 4), "\n")
ok <- c(
  check("H1, diag_only: no step", {
    options(jt.ridge = "diag_only")
    is.null(nd(h1, g1))
  }),
  check("H1, default: step from the fallback (scale = max)", {
    options(jt.ridge = "diag")
    r <- nd(h1, g1)
    print(r)
    !is.null(r) && r$scale == "max" && sum(r$step * g1) > 0
  }),
  check("H1, max only: same step as the default", {
    options(jt.ridge = "max")
    r_m <- nd(h1, g1)
    options(jt.ridge = "diag")
    r_d <- nd(h1, g1)
    isTRUE(all.equal(r_m$step, r_d$step)) && r_m$tau == r_d$tau
  })
)
h2 <- matrix(c(1e16, 0.5, 0.5, -2), 2)
g2 <- c(10, 1)
ok <- c(ok,
  check("H2 (SD at the bound, indefinite): diag scale, no fallback", {
    options(jt.ridge = "diag")
    r <- nd(h2, g2)
    print(r)
    !is.null(r) && r$scale == "diag"
  }),
  check("PD H: plain Newton (tau 0, diag)", {
    r <- nd(diag(c(2, 3)), c(1, 1))
    !is.null(r) && r$tau == 0 && isTRUE(all.equal(r$step, c(0.5, 1 / 3)))
  })
)
cat(sprintf("%d of %d pass\n", sum(ok), length(ok)))
