suppressMessages(pkgload::load_all(".", quiet = TRUE))
torch::torch_set_num_threads(1L)

source("lab/sim_smi/R/generate.R")
source("lab/sim_smi/R/analyse.R")
source("lab/sim_smi/R/summarise.R")

fixed_objects <- list(
  n = 60L,
  J = 2L,
  beta_true = 0.6,
  b_true = c(-0.5, 0.5),
  m_cut = jaba_model({
    b ~ normal(0, 10, dim = J) |> cut(from = y, mode = "deterministic")
    theta ~ laplace(normal(beta * x, 1, dim = n))
    beta ~ normal(0, 10)
    y ~ normal(theta[person] + b[item], 1)
    w ~ normal(theta + b[1], 0.4)
  }),
  m_joint = jaba_model({
    b ~ normal(0, 10, dim = J)
    theta ~ laplace(normal(beta * x, 1, dim = n))
    beta ~ normal(0, 10)
    y ~ normal(theta[person] + b[item], 1)
    w ~ normal(theta + b[1], 0.4)
  })
)

design <- SimDesign::createDesign(delta = c(0, 0.8, 1.6))
dir.create("lab/sim_smi/results", recursive = TRUE, showWarnings = FALSE)

t0 <- proc.time()[["elapsed"]]
res_full <- SimDesign::runSimulation(
  design = design,
  replications = 15L,
  generate = sim_generate,
  analyse = sim_analyse,
  summarise = sim_summarise,
  fixed_objects = fixed_objects,
  seed = c(20261201L, 20261202L, 20261203L),
  save_results = FALSE,
  verbose = FALSE
)
sec <- proc.time()[["elapsed"]] - t0
attr(res_full, "wall_sec") <- sec
saveRDS(res_full, "lab/sim_smi/results/full.rds")
cat(sprintf("Full sim (15 reps x 3 conditions = 45) finished in %.1fs\n", sec))
