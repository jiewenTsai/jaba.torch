
# louis 各磁帶佔多少記憶體：建好物件、跑過 fn 和 gr（t2 磁帶在第一次 gr 才錄），
# 再逐一刪掉每條磁帶、gc，看 RSS 降多少。另記每個階段的峰值（VmHWM，每階段前用 clear_refs 歸零）。
out_dir <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/mem"
tag <- Sys.getenv("TAG")
status_kb <- function(key) {
  ln <- grep(paste0("^", key, ":"), readLines("/proc/self/status"), value = TRUE)
  as.numeric(gsub("[^0-9]", "", ln))
}
rss_gb <- function() status_kb("VmRSS") / 1e6
hwm_gb <- function() status_kb("VmHWM") / 1e6
reset_hwm <- function() try(writeLines("5", "/proc/self/clear_refs"), silent = TRUE)
log <- data.frame(stage = character(0), rss = numeric(0), peak = numeric(0), sec = numeric(0))
mark <- function(stage, t0) {
  invisible(gc())
  log[nrow(log) + 1, ] <<- list(stage, rss_gb(), hwm_gb(), proc.time()[[3]] - t0)
  reset_hwm()
}
reset_hwm()
mark("start", proc.time()[[3]])
p_hat <- c(0.01101, 0.28265, -1.02365, 0.02304, 0.66002, 0.36236)
t0 <- proc.time()[[3]]
model <- model_or_build(tppcm_random, dat, list(), "dbg", bayes = FALSE)
names(p_hat) <- names(model$obj$par)
model$laplace_engine <- "louis"
model$sr_units <- sr_unit_info(model)
model$quad_tape <- quad_tape_choice(model, 10)$tape
mark("model_or_build + quad_tape", t0)
t0 <- proc.time()[[3]]
o10 <- adaptive_obj(model, p_hat, 10)
o10$moment_centre(p_hat)
mark("adaptive_obj + centre", t0)
t0 <- proc.time()[[3]]
o10$fn(p_hat + 0.01)
mark("fn (new point)", t0)
t0 <- proc.time()[[3]]
o10$gr(p_hat + 0.01)
mark("first gr (records t2)", t0)
t0 <- proc.time()[[3]]
o10$fn(p_hat + 0.02)
o10$gr(p_hat + 0.02)
mark("fn + gr (new point)", t0)
ee <- environment(o10$fn)
sizes <- c(n_tp = ee$n_tp, n_cc = ee$n_cc, n_x = ee$n_x, n_xl = ee$n_xl, n_t = ee$n_t)
print(sizes)
# 磁帶的運算數（只在小例子算，data.frame 本身很大）
if (Sys.getenv("OPS") == "1") {
  tps <- list(tp_l = ee$tp_l, tp_j = ee$tp_j, tp_h = ee$tp_h, tp_t2 = ee$gt$tp_t2, tp_o = ee$tp_o, tp_og = ee$tp_og,
    tp_oh = ee$tp_oh, tp_ot = ee$tp_ot, tp_wh = ee$tp_wh)
  ops <- vapply(tps, \(tp) nrow(tp$data.frame()), numeric(1))
  print(ops)
  saveRDS(ops, file.path(out_dir, sprintf("ops_%s.rds", tag)))
}
# 逐一刪掉
for (nm in c("tp_t2", "tp_wh", "tp_ot", "tp_oh", "tp_og", "tp_o", "tp_h", "tp_j", "tp_l")) {
  t0 <- proc.time()[[3]]
  if (nm == "tp_t2") ee$gt$tp_t2 <- NULL else assign(nm, NULL, envir = ee)
  mark(paste("drop", nm), t0)
}
t0 <- proc.time()[[3]]
rm(o10, ee)
mark("drop louis object", t0)
t0 <- proc.time()[[3]]
model$obj <- NULL
model$quad_tape <- NULL
mark("drop model$obj and quad_tape", t0)
log$drop_gb <- c(NA, -diff(log$rss))
print(log, digits = 3)
saveRDS(list(log = log, sizes = sizes), file.path(out_dir, sprintf("mem_%s.rds", tag)))
