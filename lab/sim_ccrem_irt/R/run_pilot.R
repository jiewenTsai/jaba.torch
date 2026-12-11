# CCREM 交叉隨機效果 IRT 前導模擬（Pilot）
# 執行方式：OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript lab/sim_ccrem_irt/R/run_pilot.R

Sys.setenv(OPENBLAS_NUM_THREADS = "1", OMP_NUM_THREADS = "1")

root_dir <- "/Users/mini25/Documents/ClaudePlay/jaba.torch/lab/sim_ccrem_irt"
dir.create(file.path(root_dir, "results"), recursive = TRUE, showWarnings = FALSE)
dir.create(file.path(root_dir, "logs"), recursive = TRUE, showWarnings = FALSE)

suppressPackageStartupMessages({
  library(SimDesign)
  library(jaba.ir)
  library(lumos)
  library(jaba.torch)
  library(jaba)
})

torch::torch_set_num_threads(1L)
if (requireNamespace("TMB", quietly = TRUE)) TMB::openmp(n = 1L)

source(file.path(root_dir, "R/generate.R"))
source(file.path(root_dir, "R/analyse.R"))
source(file.path(root_dir, "R/summarise.R"))

cat("=== 1. Large-sample generator verification ===\n")
gen_chk <- verify_generator(seed = 20261210L)
print(gen_chk)

cat("\n=== 2. RNG state integrity check (Morris 4.1) ===\n")
set.seed(20261210L)
fx_chk <- make_ccrem_fixed_objects(run_hmc = FALSE)
cond_tiny <- data.frame(P = 30L, I = 10L, sigma_i = 0.6, design_type = "complete", stringsAsFactors = FALSE)
dat_tiny <- Generate(cond_tiny, fx_chk)
seed_before <- get(".Random.seed", envir = .GlobalEnv)
invisible(fit_torch_map_block(fx_chk$model, dat_tiny$data, dat_tiny$truth))
seed_after_tmap <- get(".Random.seed", envir = .GlobalEnv)
invisible(fit_torch_elgm_block(fx_chk$model, dat_tiny$data))
seed_after_elgm <- get(".Random.seed", envir = .GlobalEnv)
invisible(fit_rtmb_map_block(fx_chk$model, dat_tiny$data))
seed_after_rmap <- get(".Random.seed", envir = .GlobalEnv)

rng_chk <- data.frame(
  method = c("torch_map", "torch_elgm", "rtmb_map"),
  seed_unchanged = c(
    identical(seed_before, seed_after_tmap),
    identical(seed_after_tmap, seed_after_elgm),
    identical(seed_after_elgm, seed_after_rmap)
  ),
  stringsAsFactors = FALSE
)
print(rng_chk)

cat("\n=== 3. Running Pilot SimDesign (4 representative conditions x 4 reps) ===\n")
pilot_design <- create_ccrem_pilot_design()
print(pilot_design)

fixed_objects <- make_ccrem_fixed_objects(
  run_hmc = TRUE,
  hmc_max_P = 100L,
  hmc_chains = 2L,
  hmc_iter = 600L,
  hmc_warmup = 300L
)

pilot_seeds <- SimDesign::genSeeds(pilot_design, iseed = 20261210L)
t0 <- proc.time()[["elapsed"]]
pilot_res <- SimDesign::runSimulation(
  design = pilot_design,
  replications = 4L,
  generate = Generate,
  analyse = Analyse,
  summarise = Summarise,
  fixed_objects = fixed_objects,
  seed = pilot_seeds,
  save = FALSE,
  store_results = TRUE,
  control = list(allow_na = TRUE, print_RAM = TRUE)
)
pilot_elapsed <- proc.time()[["elapsed"]] - t0

cat(sprintf("\nPilot finished in %.1f seconds.\n", pilot_elapsed))

pilot_bundle <- list(
  design = pilot_design,
  results = pilot_res,
  errors = SimDesign::SimExtract(pilot_res, what = "errors"),
  warnings = SimDesign::SimExtract(pilot_res, what = "warnings"),
  gen_check = gen_chk,
  rng_check = rng_chk,
  elapsed_sec = pilot_elapsed,
  iseed = 20261210L,
  replications = 4L,
  timestamp = format(Sys.time(), "%Y-%m-%d %H:%M:%S %Z")
)

saveRDS(pilot_bundle, file.path(root_dir, "results/pilot_v1.rds"))
cat("Saved pilot results to results/pilot_v1.rds\n")
