# Fork-safe persistent Python PyTorch subprocess worker manager (processx NDJSON IPC).
#
# Key guarantees (from EGM review):
#   1. Per-PID worker pool: forked mclapply/multicore children NEVER share or GC-kill the
#      parent process's worker handle (entries are keyed by paste0(Sys.getpid(), "_", num_threads)).
#   2. Zero stderr pipe deadlock: worker stderr routes to a per-worker temp log file truncated
#      after every successful fit and preserved on crash.
#   3. Thread oversubscription defense: sets all 7 OMP/MKL/OPENBLAS/VECLIB/BLIS/NUMEXPR/TORCH
#      thread env vars BEFORE spawning Python (default num_threads = 1L).
#   4. Ctrl-C / timeout / desync defense: every request carries a monotonic id; on ANY interrupt,
#      timeout, parse error, or id mismatch, unconditionally kill_tree() BEFORE unlinking temp dirs.
#   5. Long-simulation hygiene: periodic recycling at max_jobs (default 500L) or max_rss_mb (4096 MB).

`%||%` <- function(x, y) if (is.null(x)) y else x

.worker_pool <- new.env(parent = emptyenv())
.req_state <- new.env(parent = emptyenv())
.req_state$seq <- 0L

next_req_id <- function() {
  .req_state$seq <- .req_state$seq + 1L
  .req_state$seq
}

pool_key <- function(num_threads = 1L, python = NULL) {
  paste0(Sys.getpid(), "::", as.integer(num_threads), "::", python %||% "")
}

#' Locate the Python executable used by `jaba.torch`
#'
#' Resolves Python in deterministic priority order:
#' 1. Explicit `python` argument
#' 2. `getOption("jaba.torch.python")`
#' 3. Environment variable `JABA_PY_PYTHON`
#' 4. Managed virtual environment in `tools::R_user_dir("jaba.torch", "data")`
#' 5. `python3` / `python` on `PATH`
#'
#' Note: never calls `normalizePath()` on a virtualenv symlink so Python retains its venv prefix.
#'
#' @param python Optional explicit path to a Python executable.
#' @return Character path to the Python executable (or `""` if none found).
#' @export
jaba_py_python <- function(python = NULL) {
  cand <- c(
    python,
    getOption("jaba.torch.python"),
    Sys.getenv("JABA_PY_PYTHON", unset = ""),
    file.path(
      tools::R_user_dir("jaba.torch", "data"), "venv",
      if (.Platform$OS.type == "windows") "Scripts" else "bin",
      if (.Platform$OS.type == "windows") "python.exe" else "python"
    )
  )
  asked <- c(python, getOption("jaba.torch.python"), Filter(nzchar, Sys.getenv("JABA_PY_PYTHON", unset = "")))
  if (length(asked) > 0L && !file.exists(asked[1L])) {
    stop(sprintf("jaba.torch: there is no Python at %s, the place that you gave (`python =`, the option jaba.torch.python, or JABA_PY_PYTHON)", asked[1L]), call. = FALSE)
  }
  for (p in cand) {
    if (is.character(p) && length(p) == 1L && nzchar(p) && file.exists(p)) return(p)
  }
  for (bin in c("python3", "python")) {
    w <- Sys.which(bin)
    if (nzchar(w)) return(unname(w))
  }
  ""
}

#' Check whether a working Python PyTorch environment is available
#'
#' @param python Optional explicit path to a Python executable.
#' @return Logical `TRUE` if Python can import `torch`, `numpy`, and `scipy`.
#' @export
jaba_py_available <- function(python = NULL) {
  py <- jaba_py_python(python)
  if (!nzchar(py)) return(FALSE)
  res <- tryCatch(
    processx::run(
      py,
      args = c(
        "-c",
        paste(
          "import sys, torch, numpy, scipy;",
          "ver = tuple(int(x) for x in torch.__version__.split('+')[0].split('a')[0].split('b')[0].split('rc')[0].split('.')[:2]);",
          "sys.exit(0 if ver >= (2, 0) else 2)"
        )
      ),
      error_on_status = FALSE,
      timeout = 15,
      env = c("current", PYTHONDONTWRITEBYTECODE = "1", OMP_NUM_THREADS = "1")
    ),
    error = function(e) list(status = 1L)
  )
  identical(res$status, 0L)
}

#' Print diagnostic information about the `jaba.torch` Python backend
#'
#' @param python Optional explicit path to a Python executable.
#' @return Invisibly returns a list with environment status and active workers.
#' @export
jaba_py_sitrep <- function(python = NULL) {
  py <- jaba_py_python(python)
  avail <- jaba_py_available(py)
  ver <- NULL
  pyjaba_info <- NULL
  if (avail) {
    py_pkg_root <- system.file("python", package = "jaba.torch")
    old_pp <- Sys.getenv("PYTHONPATH", unset = "")
    new_pp <- if (nzchar(py_pkg_root)) {
      if (nzchar(old_pp)) paste(py_pkg_root, old_pp, sep = .Platform$path.sep) else py_pkg_root
    } else old_pp
    out <- processx::run(
      py,
      args = c(
        "-c",
        paste(
          "import torch, numpy, scipy, json;",
          "d = {'torch': torch.__version__, 'numpy': numpy.__version__, 'scipy': scipy.__version__, 'cuda': torch.cuda.is_available(), 'compile': hasattr(torch, 'compile'), 'torch_func': hasattr(torch, 'func')};",
          "import jaba_py;",
          "d['pyjaba_version'] = getattr(jaba_py, '__version__', None);",
          "d['schema_version'] = getattr(jaba_py, 'SCHEMA_VERSION', None);",
          "print(json.dumps(d))"
        )
      ),
      error_on_status = FALSE,
      timeout = 15,
      env = c("current", PYTHONPATH = new_pp, PYTHONSAFEPATH = "", PYTHONDONTWRITEBYTECODE = "1", OMP_NUM_THREADS = "1")
    )
    if (identical(out$status, 0L)) ver <- tryCatch(jsonlite::fromJSON(trimws(out$stdout)), error = function(e) NULL)
  }
  info <- list(
    package_version = as.character(utils::packageVersion("jaba.torch")),
    python = py,
    available = avail,
    versions = ver,
    pyjaba_version = if (!is.null(ver)) ver$pyjaba_version else NULL,
    schema_version = if (!is.null(ver)) ver$schema_version else NULL,
    workers = jaba_py_status()
  )
  cat(sprintf("jaba.torch %s (persistent PyTorch worker backend)\n", info$package_version))
  cat(sprintf("  Python:    %s\n", if (nzchar(py)) py else "<not found>"))
  cat(sprintf("  Available: %s\n", avail))
  if (!is.null(ver)) {
    cat(sprintf("  Packages:  torch %s, numpy %s, scipy %s (CUDA: %s, torch.compile: %s)\n",
                ver$torch, ver$numpy, ver$scipy, ver$cuda, isTRUE(ver$compile)))
    if (!is.null(ver$pyjaba_version) || !is.null(ver$schema_version)) {
      cat(sprintf("  Engine:    pyjaba %s (schema_version %s)\n",
                  ver$pyjaba_version %||% "<unknown>", ver$schema_version %||% "<unknown>"))
    }
  }
  cat(sprintf("  Workers:   %d active in PID %d\n", nrow(info$workers), Sys.getpid()))
  invisible(info)
}

#' Install an isolated Python virtual environment for `jaba.torch`
#'
#' Creates a standalone virtual environment in `envdir` (defaulting to
#' `tools::R_user_dir("jaba.torch", "data")/venv`) and installs CPU (or CUDA) `torch`, `numpy`,
#' and `scipy`. Prefers `uv` when available on `PATH`, falling back to `python3 -m venv` + `pip`.
#'
#' @param envdir Target directory for the virtual environment.
#' @param python Optional base Python executable used to create the venv.
#' @param torch_index_url PyTorch wheel index URL (defaults to CPU wheels on Linux/Windows).
#' @param extra_packages Optional additional Python packages to install.
#' @param reinstall Logical; recreate `envdir` if it already exists.
#' @return Invisibly returns the path to the installed venv Python executable.
#' @export
install_jaba_py <- function(envdir = file.path(tools::R_user_dir("jaba.torch", "data"), "venv"),
                            python = NULL,
                            torch_index_url = NULL,
                            extra_packages = character(),
                            reinstall = FALSE) {
  if (isTRUE(reinstall) && dir.exists(envdir)) unlink(envdir, recursive = TRUE, force = TRUE)
  dir.create(dirname(envdir), recursive = TRUE, showWarnings = FALSE)
  py_in_venv <- file.path(
    envdir,
    if (.Platform$OS.type == "windows") "Scripts" else "bin",
    if (.Platform$OS.type == "windows") "python.exe" else "python"
  )
  if (is.null(torch_index_url) && !identical(Sys.info()[["sysname"]], "Darwin")) {
    torch_index_url <- "https://download.pytorch.org/whl/cpu"
  }

  uv_bin <- Sys.which("uv")
  if (nzchar(uv_bin)) {
    if (!file.exists(py_in_venv)) {
      v_args <- c("venv", envdir)
      if (!is.null(python) && nzchar(python)) v_args <- c(v_args, "--python", python)
      processx::run(uv_bin, args = v_args, echo = TRUE)
    }
    t_args <- c("pip", "install", "--python", py_in_venv, "torch>=2.1")
    if (!is.null(torch_index_url)) t_args <- c(t_args, "--index-url", torch_index_url)
    processx::run(uv_bin, args = t_args, echo = TRUE)
    processx::run(uv_bin, args = c("pip", "install", "--python", py_in_venv, "numpy", "scipy", extra_packages), echo = TRUE)
  } else {
    base_py <- python %||% Sys.which("python3")
    if (!nzchar(base_py)) base_py <- Sys.which("python")
    if (!nzchar(base_py)) stop("install_jaba_py: neither `uv` nor `python3` was found on PATH", call. = FALSE)
    if (!file.exists(py_in_venv)) {
      processx::run(base_py, args = c("-m", "venv", envdir), echo = TRUE)
    }
    t_args <- c("-m", "pip", "install", "torch>=2.1")
    if (!is.null(torch_index_url)) t_args <- c(t_args, "--index-url", torch_index_url)
    processx::run(py_in_venv, args = t_args, echo = TRUE)
    processx::run(py_in_venv, args = c("-m", "pip", "install", "numpy", "scipy", extra_packages), echo = TRUE)
  }
  invisible(py_in_venv)
}

# Read exactly one complete NDJSON line from a worker process with polling (interruptible by Ctrl-C)
worker_read_json_line <- function(entry, timeout_sec = Inf) {
  proc <- entry$proc
  buf <- ""
  t_start <- proc.time()[["elapsed"]]
  repeat {
    if (!is.finite(timeout_sec)) {
      poll_ms <- 200L
    } else {
      rem <- timeout_sec - (proc.time()[["elapsed"]] - t_start)
      if (rem <= 0) stop("jaba.torch worker timed out waiting for response", call. = FALSE)
      poll_ms <- as.integer(min(200, max(10, rem * 1000)))
    }
    proc$poll_io(poll_ms)
    chunk <- proc$read_output(n = 65536L)
    if (nzchar(chunk)) {
      buf <- paste0(buf, chunk)
      nl <- regexpr("\n", buf, fixed = TRUE)
      if (nl > 0L) {
        line <- trimws(substr(buf, 1L, nl - 1L))
        if (nzchar(line)) {
          return(jsonlite::fromJSON(line, simplifyVector = TRUE))
        }
        buf <- substr(buf, nl + 1L, nchar(buf))
      }
    }
    if (!proc$is_alive()) {
      # Drain any final output written before exit
      chunk2 <- proc$read_output(n = 65536L)
      if (nzchar(chunk2)) {
        buf <- paste0(buf, chunk2)
        nl <- regexpr("\n", buf, fixed = TRUE)
        if (nl > 0L) {
          line <- trimws(substr(buf, 1L, nl - 1L))
          if (nzchar(line)) return(jsonlite::fromJSON(line, simplifyVector = TRUE))
        }
      }
      err_tail <- if (file.exists(entry$err_log)) {
        paste(utils::tail(readLines(entry$err_log, warn = FALSE), 25L), collapse = "\n")
      } else ""
      stop(sprintf("jaba.torch Python worker exited unexpectedly (status = %s):\n%s",
                   proc$get_exit_status(), err_tail), call. = FALSE)
    }
  }
}

worker_kill_entry <- function(key, entry, graceful = TRUE) {
  # Safety: never kill a worker owned by a parent PID (after fork())
  if (!identical(Sys.getpid(), entry$owner_pid)) return(invisible(FALSE))
  proc <- entry$proc
  if (!is.null(proc) && proc$is_alive()) {
    if (isTRUE(graceful)) {
      try({
        proc$write_input('{"cmd":"shutdown"}\n')
        proc$wait(1500L)
      }, silent = TRUE)
    }
    if (proc$is_alive()) try(proc$kill_tree(), silent = TRUE)
  }
  if (!is.null(entry$err_log) && file.exists(entry$err_log)) {
    try(unlink(entry$err_log, force = TRUE), silent = TRUE)
  }
  if (exists(key, envir = .worker_pool, inherits = FALSE)) {
    rm(list = key, envir = .worker_pool)
  }
  invisible(TRUE)
}

#' Start (or retrieve) the persistent Python PyTorch worker for the current R process
#'
#' @param num_threads Integer CPU thread cap (`1L` recommended, especially under parallel simulations).
#' @param python Optional explicit path to a Python executable.
#' @param startup_timeout Maximum seconds to wait for PyTorch import and ready banner.
#' @return Invisibly returns the ready-status metadata of the worker.
#' @export
jaba_py_start <- function(num_threads = 1L, python = NULL,
                          startup_timeout = getOption("jaba.torch.startup_timeout", 60)) {
  num_threads <- max(1L, as.integer(num_threads %||% 1L))
  py <- jaba_py_python(python)
  if (!nzchar(py)) {
    stop("jaba.torch: no Python executable found. Run install_jaba_py() or set options(jaba.torch.python = ...).",
         call. = FALSE)
  }
  key <- pool_key(num_threads, py)
  if (exists(key, envir = .worker_pool, inherits = FALSE)) {
    entry <- get(key, envir = .worker_pool, inherits = FALSE)
    if (identical(entry$owner_pid, Sys.getpid()) && !is.null(entry$proc) && entry$proc$is_alive()) {
      return(invisible(entry$ready_info))
    }
    if (identical(entry$owner_pid, Sys.getpid())) worker_kill_entry(key, entry, graceful = FALSE)
  }

  py_pkg_root <- system.file("python", package = "jaba.torch")
  if (!nzchar(py_pkg_root)) stop("jaba.torch: bundled inst/python/jaba_py directory not found", call. = FALSE)
  old_pp <- Sys.getenv("PYTHONPATH", unset = "")
  new_pp <- if (nzchar(old_pp)) paste(py_pkg_root, old_pp, sep = .Platform$path.sep) else py_pkg_root

  err_log <- file.path(tempdir(), sprintf("jaba_py_err_%d_%d.log", Sys.getpid(), next_req_id()))
  n_thr <- as.character(num_threads)
  worker_env <- c(
    "current",
    PYTHONPATH = new_pp,
    PYTHONSAFEPATH = "",
    PYTHONUNBUFFERED = "1",
    PYTHONIOENCODING = "utf-8",
    PYTHONDONTWRITEBYTECODE = "1",
    OMP_NUM_THREADS = n_thr,
    MKL_NUM_THREADS = n_thr,
    OPENBLAS_NUM_THREADS = n_thr,
    VECLIB_MAXIMUM_THREADS = n_thr,
    BLIS_NUM_THREADS = n_thr,
    NUMEXPR_NUM_THREADS = n_thr,
    TORCH_NUM_THREADS = n_thr
  )

  proc <- processx::process$new(
    command = py,
    args = c("-m", "jaba_py.worker"),
    stdin = "|",
    stdout = "|",
    stderr = err_log,
    supervise = TRUE,
    cleanup = TRUE,
    cleanup_tree = TRUE,
    env = worker_env
  )

  entry <- list(
    proc = proc,
    owner_pid = Sys.getpid(),
    python = py,
    num_threads = num_threads,
    err_log = err_log,
    jobs_done = 0L,
    rss_mb = 0,
    ready_info = NULL
  )
  ready <- tryCatch(
    worker_read_json_line(entry, timeout_sec = as.numeric(startup_timeout)),
    error = function(e) {
      worker_kill_entry(key, entry, graceful = FALSE)
      stop(e)
    }
  )
  if (!isTRUE(ready$ok) || !identical(ready$status, "ready")) {
    worker_kill_entry(key, entry, graceful = FALSE)
    stop("jaba.torch: Python worker did not return a valid ready banner", call. = FALSE)
  }
  schema_ver <- as.character(ready$schema_version %||% "1.0")
  schema_major <- suppressWarnings(as.integer(strsplit(schema_ver, ".", fixed = TRUE)[[1L]][1L]))
  if (is.na(schema_major) || !identical(schema_major, 1L)) {
    worker_kill_entry(key, entry, graceful = FALSE)
    stop(sprintf(
      "jaba.torch: incompatible Python worker schema_version '%s' (expected 1.x)",
      schema_ver
    ), call. = FALSE)
  }
  entry$ready_info <- ready
  assign(key, entry, envir = .worker_pool)
  invisible(ready)
}

#' Stop persistent Python PyTorch worker(s) owned by the current R process
#'
#' @return Invisibly returns the number of stopped workers.
#' @export
jaba_py_stop <- function() {
  keys <- ls(envir = .worker_pool, all.names = TRUE)
  n_stopped <- 0L
  cur_pid <- Sys.getpid()
  for (k in keys) {
    entry <- get(k, envir = .worker_pool, inherits = FALSE)
    if (identical(entry$owner_pid, cur_pid)) {
      worker_kill_entry(k, entry, graceful = TRUE)
      n_stopped <- n_stopped + 1L
    }
  }
  invisible(n_stopped)
}

#' Inspect active persistent Python PyTorch worker(s) for the current R process
#'
#' @return A `data.frame` of active workers owned by the current PID.
#' @export
jaba_py_status <- function() {
  keys <- ls(envir = .worker_pool, all.names = TRUE)
  cur_pid <- Sys.getpid()
  rows <- list()
  for (k in keys) {
    entry <- get(k, envir = .worker_pool, inherits = FALSE)
    if (!identical(entry$owner_pid, cur_pid)) next
    alive <- !is.null(entry$proc) && entry$proc$is_alive()
    rows[[length(rows) + 1L]] <- data.frame(
      owner_pid = entry$owner_pid,
      worker_pid = if (alive) entry$proc$get_pid() else NA_integer_,
      alive = alive,
      num_threads = entry$num_threads,
      jobs_done = entry$jobs_done,
      rss_mb = round(entry$rss_mb, 1),
      python = entry$python,
      stringsAsFactors = FALSE
    )
  }
  if (length(rows) == 0L) {
    return(data.frame(
      owner_pid = integer(), worker_pid = integer(), alive = logical(),
      num_threads = integer(), jobs_done = integer(), rss_mb = numeric(),
      python = character(), stringsAsFactors = FALSE
    ))
  }
  do.call(rbind, rows)
}

# Send one JSON request to the PID-local persistent worker with automatic crash/interrupt recovery
worker_send_request <- function(req, num_threads = 1L, python = NULL,
                                timeout_sec = getOption("jaba.torch.fit_timeout", Inf)) {
  num_threads <- max(1L, as.integer(num_threads %||% 1L))
  py <- jaba_py_python(python)
  jaba_py_start(num_threads = num_threads, python = py)
  key <- pool_key(num_threads, py)
  entry <- get(key, envir = .worker_pool, inherits = FALSE)

  req_id <- next_req_id()
  req$id <- req_id
  line <- paste0(jsonlite::toJSON(req, auto_unbox = TRUE, null = "null", digits = NA), "\n")

  # Any interrupt/timeout/parse failure kills the worker immediately before returning (zero stale-reply risk)
  in_flight <- TRUE
  on.exit({
    if (isTRUE(in_flight)) {
      worker_kill_entry(key, entry, graceful = FALSE)
    }
  }, add = TRUE)

  entry$proc$write_input(line)
  reply <- worker_read_json_line(entry, timeout_sec = as.numeric(timeout_sec))
  in_flight <- FALSE

  if (!identical(as.integer(reply$id %||% -1L), req_id)) {
    worker_kill_entry(key, entry, graceful = FALSE)
    stop("jaba.torch: worker response ID mismatch (stream desync); worker was reset", call. = FALSE)
  }
  if (length(reply$printed) == 1L && nzchar(reply$printed)) cat(reply$printed)  # print() in a plugin
  if (!isTRUE(reply$ok)) {
    msg <- reply$error %||% "unknown Python worker error"
    tb <- reply$traceback %||% ""
    show_tb <- isTRUE(getOption("jaba.torch.verbose", FALSE)) || !is.null(req$solver_file)
    if (show_tb && nzchar(tb)) {
      msg <- paste0(msg, "\n", tb)
    }
    stop(sprintf("jaba.torch Python engine error: %s", msg), call. = FALSE)
  }

  # Truncate stderr log after successful fit so 5,000-rep simulations never grow disk usage
  if (!is.null(entry$err_log) && file.exists(entry$err_log)) {
    try(writeLines(character(0), entry$err_log), silent = TRUE)
  }

  entry$jobs_done <- entry$jobs_done + 1L
  entry$rss_mb <- as.numeric(reply$rss_mb %||% entry$rss_mb)
  assign(key, entry, envir = .worker_pool)

  max_jobs <- as.integer(getOption("jaba.torch.max_jobs", 500L))
  max_rss <- as.numeric(getOption("jaba.torch.max_rss_mb", 4096))
  if ((max_jobs > 0L && entry$jobs_done >= max_jobs) || (max_rss > 0 && entry$rss_mb > max_rss)) {
    worker_kill_entry(key, entry, graceful = TRUE)
  }

  reply
}

.onLoad <- function(libname, pkgname) {
  reg.finalizer(.worker_pool, function(e) {
    try(jaba_py_stop(), silent = TRUE)
  }, onexit = TRUE)
}

.onUnload <- function(libpath) {
  try(jaba_py_stop(), silent = TRUE)
}
