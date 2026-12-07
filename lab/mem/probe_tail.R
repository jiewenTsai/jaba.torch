
p_hat <- c(0.01101, 0.28265, -1.02365, 0.02304, 0.66002, 0.36236)
model <- model_or_build(tppcm_random, dat, list(), "dbg", bayes = FALSE)
names(p_hat) <- names(model$obj$par)
model$laplace_engine <- "louis"
model$sr_units <- sr_unit_info(model)
model$quad_tape <- quad_tape_choice(model, 10)$tape
o10 <- adaptive_obj(model, p_hat, 10)
ee <- environment(o10$fn)
print(ls(ee))
print(sapply(c("tp_l", "tp_j", "tp_h", "tp_o", "tp_og", "tp_oh", "tp_ot", "tp_wh", "gt", "le", "n_tp", "n_cc", "n_x", "n_xl"),
  exists, envir = ee, inherits = FALSE))
