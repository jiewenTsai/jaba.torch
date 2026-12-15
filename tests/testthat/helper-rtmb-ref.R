# P4b（2026-12-15）：RTMB 參照值凍結。RTMB 引擎封存到 jaba-golden 以後，測試裡「torch 對 RTMB」的比較改讀凍結值。
# rtmb_ref(key, expr)：fixtures/rtmb_ref.rds 有 key 就回傳凍結值，不求 expr（R 的延遲求值）。
# 沒有時，只有設了 JABA_TORCH_FREEZE_RTMB=1（而且 RTMB 引擎還在）才計算並寫入；否則報錯，不悄悄跳過。
# P4b 之後這個套件裡已經沒有 RTMB 引擎（jaba_rtmb_build 等）：要重凍，到 jaba-golden/archive/jaba.torch-p4b-e848943/
# 的快照（或 commit e848943）裝起來跑
# 凍結用的是 jaba.torch a0d1198 的 RTMB 引擎（和 jaba d808f1d 同一份 engine_tmb.R）。逐檔序列執行，避免同時寫檔
rtmb_ref_path <- function() testthat::test_path("fixtures", "rtmb_ref.rds")

rtmb_ref <- function(key, expr) {
  path <- rtmb_ref_path()
  store <- if (file.exists(path)) readRDS(path) else list()
  if (!is.null(store[[key]])) return(store[[key]])
  if (!identical(Sys.getenv("JABA_TORCH_FREEZE_RTMB"), "1")) {
    stop("rtmb_ref: no frozen RTMB reference for `", key, "` (fixtures/rtmb_ref.rds)", call. = FALSE)
  }
  val <- force(expr)
  if (is.null(val)) stop("rtmb_ref: `", key, "` evaluated to NULL", call. = FALSE)
  store <- if (file.exists(path)) readRDS(path) else list()
  store[[key]] <- val
  saveRDS(store, path)
  val
}

# 常見的形狀：建一個 RTMB 模式（build 延遲求值），凍結 obj$par，以及在 at(par) 給的各點上的 fn、gr（he = TRUE 時加 he）
rtmb_eval_ref <- function(key, build, at = function(par) list(par), he = FALSE) {
  rtmb_ref(key, local({
    o <- build$obj
    pts <- at(o$par)
    list(par = o$par, pts = pts, fn = lapply(pts, o$fn), gr = lapply(pts, function(p) as.numeric(o$gr(p))),
      he = if (he) lapply(pts, o$he))
  }))
}

# 代理物件：m <- rtmb_proxy(key, jaba_rtmb_build(...))，之後照舊寫 m$obj$par、m$obj$fn(p)、m$obj$gr(p)、m$obj$he(p)、
# m$obj$report(p)。每個值以 key、函式名、求值點（十六進位浮點，逐位元）為鍵凍結；build 只在缺值時才求
rtmb_proxy <- function(key, build) {
  hx <- function(p) paste(sprintf("%a", as.numeric(p)), collapse = ",")
  at <- function(what, p, f) rtmb_ref(paste0(key, ":", what, ":", hx(p)), f())
  obj <- new.env(parent = emptyenv())
  makeActiveBinding("par", function() rtmb_ref(paste0(key, ":par"), build$obj$par), obj)
  obj$fn <- function(p) at("fn", p, function() build$obj$fn(p))
  obj$gr <- function(p) at("gr", p, function() as.numeric(build$obj$gr(p)))
  obj$he <- function(p) at("he", p, function() build$obj$he(p))
  obj$report <- function(p) at("report", p, function() build$obj$report(p))
  list(obj = obj)
}
