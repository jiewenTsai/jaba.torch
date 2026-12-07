Sys.setenv(JABA_SRC = "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/snap")
for (k in c("2pl", "grm")) {
  Sys.setenv(M2 = k)
  source("/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/lab/research/s2/m2_head.R")
  model <- jaba(model_def, dat)
  print(model)
  ul <- sr_unit_info(model)$ul
  fu <- model$make_unit_f(ul$unit_gid, ul$n_unit)
  b <- as.list(body(fu))
  txt <- vapply(b, \(s) paste(deparse(s, width.cutoff = 500), collapse = " "), character(1))
  cat(txt[grepl("^\\.llu <- \\.llu", txt)], sep = "\n")
  print(names(model$obj$par))
  print(sapply(model$ir$layer$transform, \(x) x$kind))
}
