# classify a built jaba model's generated RTMB code: what would not map to batched torch ops
call_heads <- function(e) {
  out <- character(0)
  walk <- function(x) {
    if (is.call(x)) {
      h <- x[[1]]
      if (is.name(h)) out <<- c(out, as.character(h))
      else if (is.call(h) && identical(h[[1]], as.name("::"))) out <<- c(out, paste0(h[[2]], "::", h[[3]]))
      for (a in as.list(x)[-1]) if (!missing(a)) walk(a)
      if (is.call(h)) walk(h)
    }
  }
  walk(e)
  out
}

classify_model <- function(mod) {
  code <- mod$code_text
  if (is.null(code)) return(NULL)
  ex <- tryCatch(parse(text = code), error = function(e) NULL)
  heads <- if (is.null(ex)) character(0) else unique(call_heads(ex[[1]]))
  body_lines <- code[!grepl("RTMB::AD\\(\\.init|RTMB::OBS\\(|^\\s*\\.tr <- |<- \\.tr\\$x|\\.jac \\+ \\.tr\\$jac|\\.put_random\\(",
    code)]
  lhs_idx <- grepl("^\\s*[A-Za-z_.][A-Za-z0-9_.]*\\[[^<]*\\]\\s*<-", body_lines)
  cdf_funs <- c("pnorm", "plogis", "pgamma", "pexp", "pweibull", "pbeta", "RTMB::pnorm", "pt")
  data.frame(
    n_row_loops = mod$size[["row_loops"]] %||% NA,
    n_vec_lines = mod$size[["vectorized"]] %||% NA,
    row_loop = any(grepl("for \\(\\.q in seq_len\\(nrow\\(\\.rows", code)),
    level_rec = any(grepl("\\.i[0-9]+_[A-Za-z0-9_]+_L[0-9]+", code)),
    marginalize = any(grepl("\\.lzs|\\.kz", code)),
    cdf = any(heads %in% cdf_funs),
    scatter = any(lhs_idx),
    mvn = any(grepl("\\.d_dmnorm_rows|dmvnorm|\\.d_dmnorm\\b|\\.d_dwish|logdet|solve\\(|chol\\(", code)),
    lse = any(grepl("\\.lse(_n)?\\(|logspace_add", body_lines)),
    other_loop = any(grepl("for \\(", code) & !grepl("for \\(\\.q in seq_len\\(nrow\\(\\.rows|for \\(\\.kz in", code)),
    dens = paste(sort(unique(grep("^\\.d_", heads, value = TRUE))), collapse = " "),
    funs = paste(sort(setdiff(heads, c(grep("^\\.d_", heads, value = TRUE)))), collapse = " "),
    layers = paste(c(if (length(mod$layers$random)) "laplace", if (length(mod$layers$sr)) "quad",
      if (length(mod$layers$marginalize)) "marg"), collapse = "+"),
    bayes = isTRUE(mod$bayes),
    stringsAsFactors = FALSE
  )
}
