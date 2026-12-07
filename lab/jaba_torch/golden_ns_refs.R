# golden 的案例 rds 裡，哪些東西的環境鏈指到 namespace:jaba（readRDS 時會默默載入另外安裝的 jaba）
gdir <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch/checks/golden"
reg <- read.csv(file.path(gdir, "registry.csv"), stringsAsFactors = FALSE)
chain_hits <- function(en) {
  while (!identical(en, emptyenv())) {
    if (isNamespace(en) && environmentName(en) == "jaba") return(TRUE)
    en <- parent.env(en)
  }
  FALSE
}
walk <- function(x, path, seen, depth = 0) {
  if (depth > 15 || is.primitive(x)) return(character(0))
  en <- if (is.function(x)) environment(x) else if (is.environment(x)) x else attr(x, ".Environment")
  out <- character(0)
  if (is.environment(en)) {
    if (chain_hits(en)) return(paste(path, class(x)[1]))
    if (is.environment(x)) {
      key <- format(x)
      if (!is.null(seen[[key]]) || identical(x, globalenv())) return(out)
      assign(key, TRUE, envir = seen)
      for (nm in setdiff(ls(x, all.names = TRUE), "...")) {
        v <- tryCatch(get(nm, envir = x, inherits = FALSE), error = function(e) NULL)
        out <- c(out, walk(v, paste0(path, "$", nm), seen, depth + 1))
      }
      return(out)
    }
  }
  if (is.list(x)) for (i in seq_along(x)) out <- c(out, walk(x[[i]], paste0(path, "[[", i, "]]"), seen, depth + 1))
  for (a in setdiff(names(attributes(x)), c("names", "dim", "dimnames", "row.names"))) {
    out <- c(out, walk(attr(x, a), paste0(path, "@", a), seen, depth + 1))
  }
  out
}
hits <- lapply(seq_len(nrow(reg)), \(i) walk(readRDS(file.path(gdir, reg$path[i])), reg$id[i], new.env()))
n_hit <- lengths(hits)
cat("cases with a reference into namespace:jaba:", sum(n_hit > 0), "of", nrow(reg), "\n")
tab <- table(sub("^g[0-9]+", "", unlist(lapply(hits, head, 1))))
print(head(sort(tab, decreasing = TRUE), 15))
cat("ids:", reg$id[n_hit > 0], "\n")
