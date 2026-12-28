# Auto-discover workspace PoC venv during local dev / CI if JABA_PY_PYTHON is not set
if (!nzchar(Sys.getenv("JABA_PY_PYTHON", unset = "")) && is.null(getOption("jaba.torch.python"))) {
  for (cand in c(
    "py_jaba_bench/.venv/bin/python",
    "../../py_jaba_bench/.venv/bin/python",
    "../../../py_jaba_bench/.venv/bin/python",
    "../../../../py_jaba_bench/.venv/bin/python"
  )) {
    if (file.exists(cand)) {
      # Keep symlink path intact (do NOT normalizePath the python binary itself!)
      dir_abs <- normalizePath(dirname(cand), mustWork = TRUE)
      options(jaba.torch.python = file.path(dir_abs, basename(cand)))
      break
    }
  }
}

skip_if_no_jaba_py <- function() {
  if (!jaba.torch::jaba_py_available()) {
    testthat::skip("Python PyTorch environment not available (set JABA_PY_PYTHON or run install_jaba_py())")
  }
}
