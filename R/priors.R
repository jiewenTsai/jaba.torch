# 預設先驗：BUGS 碼裡沒有寫 `~` 的未知數，jaba 補上（自己寫的先驗一律優先；只在簡易介面）
# - 標準差（分配的 sd =）：PC prior（Simpson et al. 2017），P(sigma > U) = 0.01
# - 精準度（dnorm 的第二個位置或 tau =）：同一個 PC prior 換算到精準度（INLA 的 pc.prec）
# - 係數、平均：N(0, sd = 10 U)
# - 機率（dbern、dbin 的 prob）：Uniform(0, 1)；類別比例（dcat 的 prob）：Dirichlet(1, ..., 1)
# U：這個參數影響到的資料若是常態（dnorm、dt），取那些資料的 SD；否則 3（logit、log 等連結的線性預測量尺度）
# ML 只用到先驗的範圍（例如標準差是正的），數值要到 jaba_elgm()／jaba_mcmc() 才用到

# 未知數出現在分配的哪個位置：sd、精準度、變異數、機率、類別比例，或其他（係數）
prior_roles <- function(code, vars) {
  roles <- setNames(rep("coef", length(vars)), vars)
  positional <- list(dnorm = c("mean", "tau"), dlnorm = c("meanlog", "taulog"), dt = c("mu", "tau", "df"),
    dlogis = c("location", "tau"), dbern = "prob", dbin = c("prob", "size"), dcat = "prob",
    dordlogit = c("eta", "cut"),
    dordprobit = c("eta", "cut"), dpcm = c("eta", "cut", "disc"),
    dtppcm = c("eta", "cut", "disc"), dcatlogit = "z", dshash = c("mu", "sigma", "nu", "tau"),
    dald = c("mu", "sigma", "tau"))
  bare <- function(a) {
    if (is.name(a)) return(as.character(a))
    if (is.call(a) && identical(a[[1]], as.name("[")) && is.name(a[[2]])) return(as.character(a[[2]]))
    # 序位分配的 scale：cut[1:K] / s[g[i]]
    if (is.call(a) && identical(a[[1]], as.name("/"))) return(bare(a[[2]]))
    NA_character_
  }
  rank <- c(coef = 0, prob = 1, simplex = 1, cut = 1, var = 2, prec = 2, sd = 3)
  set_role <- function(v, r) {
    if (rank[[r]] > rank[[roles[[v]]]]) roles[[v]] <<- r
  }
  arg_role <- function(dist, nm) {
    if (nm %in% c("sd", "sdlog", "sigma", "scale")) return("sd")
    if (dist %in% c("dshash", "dald") && nm == "tau") return("coef")
    if (nm %in% c("tau", "taulog")) return("prec")
    if (nm == "var") return("var")
    if (dist == "dcat" && nm == "prob") return("simplex")
    if (dist %in% c("dordlogit", "dordprobit", "dpcm", "dtppcm") && nm == "cut") return("cut")
    if (nm == "prob") return("prob")
    "coef"
  }
  walk <- function(e) {
    if (!is.call(e)) return(invisible())
    if (identical(e[[1]], as.name("~"))) {
      rhs <- e[[3]]
      if (is.call(rhs) && identical(rhs[[1]], as.name("T"))) rhs <- rhs[[2]]
      if (!is.call(rhs)) return(invisible())
      dist <- as.character(rhs[[1]])
      args <- as.list(rhs)[-1]
      nms <- names(args)
      if (is.null(nms)) nms <- rep("", length(args))
      pos <- positional[[dist]]
      n_pos <- 0
      for (k in seq_along(args)) {
        nm <- nms[k]
        if (nm == "") {
          n_pos <- n_pos + 1
          nm <- if (n_pos <= length(pos)) pos[n_pos] else ""
        }
        v <- bare(args[[k]])
        if (is.na(v) || !v %in% vars) next
        set_role(v, arg_role(dist, nm))
      }
      return(invisible())
    }
    for (a in call_args(e)) walk(a)
  }
  walk(code)
  roles
}

# 參數 v 影響到的資料是常態時，用資料的 SD 當尺度 U，否則 `link`（連結函數的尺度，例如 logit）
# 先驗用 link = 3：P(SD > 1) = 0.01 在 logit 尺度上太強（150 群的 logistic 模式實測，tau 的後驗中位數
# 1.73，ML 1.93，half-normal(0, 5) 1.99）。起始值仍用 1
prior_scale <- function(ir, v, data, link = 1) {
  if (is.null(ir$vars[[v]])) return(link)
  deps <- ir_data_dependents(ir, v)
  if (length(deps) == 0) return(link)
  dists <- unique(ir_row_dist(ir, deps))
  if (!all(dists %in% c("dnorm", "dt"))) return(link)
  dvars <- unique(vapply(ir$decls[unique(ir$row_decl[deps])], `[[`, character(1), "target"))
  vals <- unlist(lapply(data[intersect(dvars, names(data))], as.numeric))
  s <- stats::sd(vals, na.rm = TRUE)
  if (is.finite(s) && s > 0) signif(s, 3) else link
}


