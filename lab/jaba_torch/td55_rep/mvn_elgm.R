src <- readLines("fast_logit.R"); eval(parse(text = src[1:grep("^})", src)[2]]))
t0 <- proc.time()[3]; f <- m |> fit(dat, method = "elgm"); cat("elgm backend", f$backend, "time", round(proc.time()[3] - t0, 1), "\n"); print(head(f$summary, 4))
