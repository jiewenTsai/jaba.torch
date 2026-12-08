# Layer 1 (jaba.ir) -> torch backend adapter (`ir_to_torch()`)
# `ir_validate()` and `ir_to_rtmb()` are imported from `jaba.ir`.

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
