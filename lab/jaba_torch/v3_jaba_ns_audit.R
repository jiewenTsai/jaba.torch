# 哪些 golden 案例的 rds 帶著指向已安裝 jaba 的 closure 或環境（readRDS 時 R 會載入已安裝的 jaba）。
# 逐案走過 case 物件（含 jaba_dsl 的 env 裡的變數，往下走一般環境，不進命名空間與 globalenv），
# 記下環境是 namespace:jaba（或以它為 topenv）的 closure 在物件裡的位置。另記 dsl 的式子與其他引數用到的名字，
# 判斷那個帶 jaba closure 的變數在重播時會不會被求值（used）。不載入分叉版（--vanilla 下 readRDS 才會載入 jaba）。
# 用法：Rscript v3_jaba_ns_audit.R <out.csv>
out_csv <- commandArgs(trailingOnly = TRUE)[1]
root <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch"
gdir <- file.path(root, "checks", "golden")
reg <- utils::read.csv(file.path(gdir, "registry.csv"), stringsAsFactors = FALSE)
is_jaba_env <- function(e) {
  if (!is.environment(e)) return(FALSE)
  te <- tryCatch(topenv(e), error = function(err) emptyenv())
  identical(environmentName(te), "jaba") && isNamespace(te)
}
hits <- list()
seen_env <- new.env()
walk <- function(x, path, seen) {
  if (is.function(x) && !is.primitive(x)) {
    e <- environment(x)
    if (is_jaba_env(e)) {
      calls <- all.names(body(x))
      ns_only <- if ("jaba" %in% loadedNamespaces()) {
        nsj <- asNamespace("jaba")
        unique(calls[vapply(calls, \(n) exists(n, envir = nsj, inherits = FALSE), logical(1))])
      } else character()
      hits[[length(hits) + 1]] <<- data.frame(path = path, what = "closure",
        env = if (identical(e, asNamespace("jaba"))) "namespace:jaba" else "env under namespace:jaba",
        jaba_names = paste(ns_only, collapse = " "),
        body = substr(paste(deparse(x), collapse = " "), 1, 300))
    }
    return(invisible())
  }
  if (is.environment(x)) {
    if (is_jaba_env(x)) {
      hits[[length(hits) + 1]] <<- data.frame(path = path, what = "environment",
        env = environmentName(topenv(x)), jaba_names = "", body = "")
      return(invisible())
    }
    if (isNamespace(x) || identical(x, globalenv()) || identical(x, emptyenv()) || identical(x, baseenv()) ||
      !is.null(attr(x, "name")) || environmentName(x) != "") return(invisible())
    key <- format(x)
    if (key %in% seen_env$keys) return(invisible())
    seen_env$keys <- c(seen_env$keys, key)
    for (n in ls(x, all.names = TRUE)) {
      v <- tryCatch(get(n, envir = x, inherits = FALSE), error = function(e) NULL)
      if (!is.null(v)) walk(v, paste0(path, "<env>$", n), seen)
    }
    return(invisible())
  }
  if (is.list(x) || is.pairlist(x)) {
    nm <- names(x)
    for (i in seq_along(x)) {
      lab <- if (!is.null(nm) && nzchar(nm[i])) nm[i] else paste0("[[", i, "]]")
      if (!is.null(x[[i]])) walk(x[[i]], paste0(path, "$", lab), seen)
    }
  }
  a <- attributes(x)
  for (n in setdiff(names(a), c("names", "dim", "dimnames", "class", "row.names", "levels"))) {
    walk(a[[n]], paste0(path, "@", n), seen)
  }
  invisible()
}
rows <- list()
for (i in seq_len(nrow(reg))) {
  before <- "jaba" %in% loadedNamespaces()
  case <- readRDS(file.path(gdir, reg$path[i]))
  after <- "jaba" %in% loadedNamespaces()
  hits <- list()
  seen_env$keys <- character()
  walk(case, "case", NULL)
  if (length(hits) > 0 || (!before && after)) {
    h <- if (length(hits)) do.call(rbind, hits) else data.frame(path = NA, what = NA, env = NA, jaba_names = NA, body = NA)
    # 重播用到的名字：每個引數（dsl 取式子）裡的所有名字
    used_names <- unique(unlist(lapply(case$args, \(a) {
      if (inherits(a, "jaba_dsl")) all.names(a$expr) else if (is.language(a)) all.names(a) else character()
    })))
    top_var <- sub("^[^<]*<env>\\$([^$<@]+).*$", "\\1", h$path)
    h$used <- ifelse(grepl("<env>", h$path), top_var %in% used_names, NA)
    h$top_var <- ifelse(grepl("<env>", h$path), top_var, NA)
    rows[[length(rows) + 1]] <- cbind(id = reg$id[i], loaded_here = !before && after, h)
  }
}
out <- do.call(rbind, rows)
utils::write.csv(out, out_csv, row.names = FALSE)
cat(sprintf("cases with jaba references: %d\n", length(unique(out$id))))
print(table(out$id))
agg <- do.call(rbind, lapply(split(out, out$id), \(d) data.frame(id = d$id[1], n_closure = sum(d$what %in% "closure"),
  top_vars = paste(unique(stats::na.omit(d$top_var)), collapse = " "), any_used = any(d$used %in% TRUE),
  non_env = sum(!grepl("<env>", d$path) & !is.na(d$path)))))
print(agg, right = FALSE)
cat(sprintf("cases: %d; with a jaba closure reached by the replay (used): %d; jaba closure outside the dsl env: %d\n",
  nrow(agg), sum(agg$any_used), sum(agg$non_env > 0)))
