# Thin graph visualization wrappers for jaba.torch delegating to jaba.ir

jaba_torch_resolve_ir <- function(x, data = NULL, coords = NULL) {
  if (inherits(x, "jaba_dsl")) {
    if (is.null(data)) stop("jaba.torch: supply `data` to visualize an uncompiled jaba_model()", call. = FALSE)
    if (is.data.frame(data)) data <- as.list(data)
    tr <- jaba.ir::dsl_translate(x, data, coords = coords)
    ir <- jaba.ir::ir_compile(tr$code, tr$data)
    return(jaba.ir::ir_graph_plan(ir, rules = tr$rules %||% list()))
  }
  if (inherits(x, "jaba_check_result")) return(jaba_torch_resolve_ir(x$model, x$data, x$coords))
  if (inherits(x, "lumos_fit") && !is.null(x$jaba_call$model)) {
    return(jaba_torch_resolve_ir(x$jaba_call$model, x$jaba_call$data, x$jaba_call$coords))
  }
  x
}

#' Visualize a jaba.torch model's dependency or inference-plan graph
#'
#' Delegates to [jaba.ir::ir_mermaid()], [jaba.ir::ir_dot()], and
#' [jaba.ir::ir_plot()]. Accepts a `jaba_dsl` (with `data`), a
#' `jaba_check_result`, or a `lumos_fit` returned by [jaba_fit()].
#'
#' @param x A `jaba_dsl`, `jaba_check_result`, `lumos_fit`, `jaba_ir`, or `jaba_ir_graph_plan`.
#' @param data Optional data list when `x` is an uncompiled `jaba_dsl`.
#' @param view One of `"plan"`, `"dag"`, or `"moral"`.
#' @param ... Additional arguments forwarded to `jaba.ir::ir_mermaid()`, `ir_dot()`, or `ir_plot()`.
#' @export
jaba_mermaid <- function(x, data = NULL, view = c("plan", "dag", "moral"), ...) {
  jaba.ir::ir_mermaid(jaba_torch_resolve_ir(x, data = data), view = match.arg(view), ...)
}

#' @rdname jaba_mermaid
#' @export
jaba_dot <- function(x, data = NULL, view = c("plan", "dag", "moral"), ...) {
  jaba.ir::ir_dot(jaba_torch_resolve_ir(x, data = data), view = match.arg(view), ...)
}

#' @rdname jaba_mermaid
#' @export
jaba_plot_graph <- function(x, data = NULL, view = c("plan", "dag", "moral"), ...) {
  jaba.ir::ir_plot(jaba_torch_resolve_ir(x, data = data), view = match.arg(view), ...)
}
