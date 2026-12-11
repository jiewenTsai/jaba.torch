# CCREM 交叉隨機效果 IRT 正式模擬（Full 24 conditions x 500 replications）
# 建議背景執行：
#   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nohup Rscript lab/sim_ccrem_irt/R/run_full.R > lab/sim_ccrem_irt/logs/full_v1.log 2>&1 &

Sys.setenv(OPENBLAS_NUM_THREADS = "1", OMP_NUM_THREADS = "1")

root_dir <- "/Users/mini25/Documents/ClaudePlay/jaba.torch/lab/sim_ccrem_irt"
dir.create(file.path(root_dir, "results"), recursive = TRUE, showWarnings = FALSE)
dir.create(file.path(root_dir, "logs"), recursive = TRUE, showWarnings = FALSE)
setwd(root_dir)

suppressPackageStartupMessages({
  library(SimDesign)
  library(jaba.ir)
  library(lumos)
  library(jaba.torch)
  library(jaba)
})

source(file.path(root_dir, "R/generate.R"))
source(file.path(root_dir, "R/analyse.R"))
source(file.path(root_dir, "R/summarise.R"))

# 平行化安全：將所有自訂 helper 函式與腳本路徑打包進 fixed_objects，避免 PSOCK worker 找不到函式
design <- create_ccrem_design()
fixed_objects <- make_ccrem_fixed_objects(
  run_hmc = TRUE,
  hmc_max_P = 300L,
  hmc_chains = 2L,
  hmc_iter = 1000L,
  hmc_warmup = 500L
)
fixed_objects$root_dir <- root_dir

# 包裝器：確保每個 worker 首次執行時載入 helper 並鎖定單執行緒
Generate_w <- function(condition, fixed_objects) {
  if (!exists("build_sparse50_pairs", mode = "function")) {
    source(file.path(fixed_objects$root_dir, "R/generate.R"))
  }
  Generate(condition, fixed_objects)
}

Analyse_w <- function(condition, dat, fixed_objects) {
  if (!exists("fit_torch_map_block", mode = "function")) {
    source(file.path(fixed_objects$root_dir, "R/analyse.R"))
    torch::torch_set_num_threads(1L)
    if (requireNamespace("TMB", quietly = TRUE)) TMB::openmp(n = 1L)
  }
  Analyse(condition, dat, fixed_objects)
}

Summarise_w <- function(condition, results, fixed_objects) {
  if (!exists("summarise_one_par", mode = "function")) {
    source(file.path(fixed_objects$root_dir, "R/summarise.R"))
  }
  Summarise(condition, results, fixed_objects)
}

full_seeds <- SimDesign::genSeeds(design, iseed = 20261210L)

# macOS 載入 libtorch 後禁止 fork()，改用明確 PSOCK cluster 啟動乾淨 worker
cl <- parallel::makePSOCKcluster(4L)
on.exit(parallel::stopCluster(cl), add = TRUE)

res <- SimDesign::runSimulation(
  design = design,
  replications = 500L,
  generate = Generate_w,
  analyse = Analyse_w,
  summarise = Summarise_w,
  fixed_objects = fixed_objects,
  packages = c("jaba.ir", "lumos", "jaba.torch", "jaba", "torch", "RTMB", "TMB", "tmbstan", "rstan"),
  seed = full_seeds,
  parallel = TRUE,
  cl = cl,
  filename = "results/full_v1",
  save_results = TRUE,
  store_results = FALSE,
  max_errors = 50L,
  control = list(allow_na = TRUE, print_RAM = TRUE, max_RAM = "12GB")
)

saveRDS(res, file.path(root_dir, "results/full_v1_summary.rds"))
cat("Full simulation completed and saved to results/full_v1_summary.rds\n")
