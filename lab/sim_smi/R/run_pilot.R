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
res_pilot <- SimDesign::runSimulation(
  design = design,
  replications = 4L,
  generate = sim_generate,
  analyse = sim_analyse,
  summarise = sim_summarise,
  fixed_objects = fixed_objects,
  seed = rep(20261208L, nrow(design)),
  save_results = FALSE,
  verbose = FALSE
)
sec <- proc.time()[["elapsed"]] - t0
saveRDS(res_pilot, "lab/sim_smi/results/pilot.rds")
cat(sprintf("Pilot (4 reps x 3 conditions = 12) finished in %.1fs\n", sec))
print(res_pilot[, c("delta", "cut_det_bias", "smi_050_bias", "smi_100_bias", "joint_elgm_bias", "smi_050_ess_ratio_mean", "smi_100_ess_ratio_mean")])
