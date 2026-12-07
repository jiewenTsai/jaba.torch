# Z6: dump model code of every golden case (read-only)
root <- "/home/jw/Documents/ClaudePlayUbuntu/lab20261207-jaba.torch/jaba.torch"
gdir <- file.path(root, "checks", "golden", "cases")
inv <- read.csv(file.path(root, "lab/jaba_torch/d1_inventory.csv"))
fs <- sort(list.files(gdir, "^[gx][0-9]+\\.rds$", full.names = TRUE))
out <- lapply(fs, function(f) {
  x <- readRDS(f)
  a <- x$args
  m <- a[[1]]
  txt <- if (is.list(m) && !is.null(m$expr)) paste(deparse(m$expr, width.cutoff = 500L), collapse = " ") else paste(deparse(m, width.cutoff = 500L), collapse = " ")
  oth <- setdiff(names(a), c("", "data"))
  data_info <- if (!is.null(a$data)) paste(class(a$data)[1], paste(dim(a$data), collapse = "x")) else ""
  data.frame(id = x$id, file = x$file, test = substr(x$test, 1, 90), method = if (is.null(a$method)) "" else paste(deparse(a$method), collapse = ""),
             args = paste(oth, collapse = ";"), data = data_info, model = gsub("\\s+", " ", txt))
})
d <- do.call(rbind, out)
d$scope <- inv$scope[match(d$id, inv$id)]
d$why <- inv$why[match(d$id, inv$id)]
write.csv(d, "z6_models.csv", row.names = FALSE)
cat(nrow(d), "cases;", sum(d$scope == "D1", na.rm = TRUE), "D1\n")
reg <- read.csv(file.path(root, "checks/golden/registry.csv"))
d2 <- merge(d, reg[, c("id", "mplus", "lap_class", "psych", "torch_scan", "torch_dens", "torch_layers", "sr", "random", "marginalize", "bayes", "is_cut", "methods")], by = "id", all = TRUE)
write.csv(d2, "z6_models.csv", row.names = FALSE)
cat(nrow(d2), "rows after merge\n")
