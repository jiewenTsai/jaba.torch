library(testthat)
library(jaba.torch)

# All test files, or a part of them: JABA_TEST_PART="2/4" runs the second of four parts (.github/workflows).
part <- Sys.getenv("JABA_TEST_PART")
part <- as.integer(strsplit(if (nzchar(part)) part else "1/1", "/", fixed = TRUE)[[1]])
files <- sort(sub("^test-(.*)[.]R$", "\\1", list.files("testthat", "^test-.*[.]R$")), method = "radix")

# The files that take longest without the C++ engine, slowest first. They are dealt out before the others: 1 2 3 4 4 3 2 1 1 2 ...
slow <- c("fixed-elements", "cut-scales", "dense-check", "fix-cut-classes", "laplace-se", "smooth-curve", "cut-rtmb", "raw-predictors",
  "map-priors", "casewise", "cut-units", "unbalanced-index", "factor-labels")
files <- c(intersect(slow, files), setdiff(files, slow))
deal <- rep_len(c(seq_len(part[2]), rev(seq_len(part[2]))), length(files))

test_check("jaba.torch", filter = paste0("^(", paste(files[deal == part[1]], collapse = "|"), ")$"))
