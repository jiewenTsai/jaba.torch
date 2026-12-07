# 載入 jaba（worktree 原始碼，pkgload）與 jaba.torch 原型。原型放在 parent = jaba 命名空間的環境裡，
# 等於正式套件用 jaba::: 取內部函數；用到哪些，jt_needs.R 會列出來
suppressMessages(pkgload::load_all(Sys.getenv("JABA_SRC"), quiet = TRUE))
jt <- new.env(parent = asNamespace("jaba"))
sys.source("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/jaba_torch/jt_core.R", envir = jt)
sys.source("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/jaba_torch/jt_louis.R", envir = jt)

status_kb <- function(key) {
  ln <- grep(paste0("^", key, ":"), readLines("/proc/self/status"), value = TRUE)
  as.numeric(gsub("[^0-9]", "", ln))
}
reset_hwm <- function() try(writeLines("5", "/proc/self/clear_refs"), silent = TRUE)
hwm_gb <- function() status_kb("VmHWM") / 1e6
rss_gb <- function() status_kb("VmRSS") / 1e6

# adaptive_obj() 的前半（TMB Laplace 物件給聯合眾數與 Hessian），後半換成 torch 版
jt_adaptive_obj <- function(model, par, q, n_chunk) {
  lap <- model$obj
  sr <- model$layers$sr
  lap$fn(par)
  lp <- eng_last_par(lap)
  rnd <- eng_random_index(lap)
  hess <- eng_inner_hessian(lap, lp)
  start <- eng_par_list(lap, par)
  rnd_names <- names(lp)[rnd]
  pos <- unlist(lapply(sr, \(v) which(rnd_names == v)))
  model$sr_units <- sr_unit_info(model)
  jt$jt_louis_obj(model, par, q, lap, lp, hess, start, pos, lp[rnd][pos], n_chunk = n_chunk)
}
