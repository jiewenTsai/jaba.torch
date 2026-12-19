S <- "<scratch>/os/"; G <- file.path(Sys.getenv("JABA_GOLDEN", "../../jaba-golden"), "golden/")
.libPaths(c(paste0(S, Sys.getenv("LIB", "lib15")), .libPaths())); suppressMessages({library(jaba); library(jaba.torch)}); torch::torch_set_num_threads(1L); options(jaba.internal_bugs = TRUE)
reg <- read.csv(paste0(G, "registry.csv"), stringsAsFactors = FALSE)
# 用 jaba 重建到 IR（不估計），再交給 torch 後端。回傳 prog 的 list（cut 模式可能有兩個模組）
build_prog <- function(id) {
  case <- readRDS(paste0(G, "cases/", id, ".rds")); a <- case$args; bc <- jaba:::jaba_build_code
  if (!is.null(case$seed)) assign(".Random.seed", case$seed, envir = globalenv())
  nms <- if (is.null(names(a))) rep("", length(a)) else names(a)
  if (!is.null(a$method)) { mm <- jaba:::match_method(a$method); a <- c(a[nms == ""], a[intersect(nms[nms != ""], setdiff(names(formals(bc)), c("method", "...")))]); if (mm %in% c("bayes", "mcmc", "stan")) a$bayes <- TRUE }
  mod <- suppressWarnings(suppressMessages(do.call(bc, a, quote = TRUE)))
  if (is.null(mod$obj) && !is.null(mod$model)) mod <- mod$model
  if (is.null(mod$ir)) stop("no ir: ", paste(head(names(mod), 12), collapse = ","))
  prog <- jaba.torch:::torch_program(mod$ir, map = mod$input$map %||% list()); prog$meta$unit_cache <- new.env(parent = emptyenv()); prog$meta$sr_adaptive <- mod$sr_adaptive
  list(prog = prog, fn_ref = mod$obj, mod = mod)
}
`%||%` <- function(x, y) if (is.null(x)) y else x
