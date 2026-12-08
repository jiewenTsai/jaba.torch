# Layer 1 (jaba.ir) Dual-Backend Contract: to-rtmb & to-torch
# Defines the explicit boundary between Layer 1 (frontend / IR / transforms / static lowering)
# and Layer 3 inference engines (jaba RTMB vs jaba.torch).

ir_validate <- function(ir) {
  if (!is.list(ir)) {
    stop("jaba.ir: `ir` must be a list", call. = FALSE)
  }
  req <- c("values", "layer")
  miss <- setdiff(req, names(ir))
  if (length(miss) > 0L) {
    stop(sprintf("jaba.ir: `ir` is missing required field(s): %s", paste(miss, collapse = ", ")), call. = FALSE)
  }
  if (!is.list(ir$layer) || is.null(ir$layer$transform)) {
    stop("jaba.ir: `ir$layer$transform` is required", call. = FALSE)
  }
  kinds <- vapply(ir$layer$transform, \(x) x$kind %||% "", character(1))
  bad <- setdiff(unique(kinds), c("identity", "log", "simplex", "pd"))
  if (length(bad) > 0L) {
    stop(sprintf("jaba.ir: unknown transform kind(s): %s", paste(bad, collapse = ", ")), call. = FALSE)
  }
  invisible(TRUE)
}

ir_to_rtmb <- function(model) {
  if (!is.list(model) || is.null(model$ir)) {
    stop("jaba.ir: `ir_to_rtmb()` requires a built model containing `$ir`", call. = FALSE)
  }
  ir_validate(model$ir)
  if (is.null(model$obj)) {
    stop("jaba.ir: `ir_to_rtmb()` requires compiled RTMB objective `$obj`", call. = FALSE)
  }
  list(
    backend = "rtmb",
    obj = model$obj,
    ir = model$ir,
    layers = model$layers,
    idx = model$idx
  )
}

ir_to_torch <- function(model, ul = NULL, par = model$obj$par, fail = \(why) stop(why, call. = FALSE)) {
  if (!is.list(model) || is.null(model$ir)) {
    fail("jaba.ir: `ir_to_torch()` requires a built model containing `$ir`")
  }
  ir_validate(model$ir)
  tr_err <- torch_ir_check_transforms(model)
  if (!is.null(tr_err)) fail(tr_err)

  if (is.null(ul) && length(model$layers$random) > 0L) {
    ul <- unit_labels(model$ir, model$layers$random, character(), model$idx)
  }
  prep <- torch_prepare(model, ul = ul)
  lay <- torch_layout(prep)
  tmb <- model$obj
  base <- eng_par_list(tmb, par)
  phi_vars <- setdiff(names(base), model$layers$random)
  ir_spec <- torch_ir_phi_spec(phi_vars, tmb, model$ir, par = par, fail = fail)

  list(
    backend = "torch",
    prep = prep,
    lay = lay,
    ir_spec = ir_spec,
    lower = list(
      linear = ir_lower_linear,
      scale = ir_lower_scale,
      x = ir_lower_x
    )
  )
}
