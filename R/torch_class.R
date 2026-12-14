# 從 jaba.ir 的程式把積分結構分一次類（r10 引擎設計 A1，plans/eng/r10_engine_design.md §2）。
# A1 只分類、只報告，不改分派：as_objective() 照舊試快路徑，分類結果放在 obj$env$jt_class 和 fit$class。
#   類 0：沒有潛在變數（torch_outer）
#   類 1：獨立單位（塊對角）：全部潛在變數一起做 unit_labels，每個元素都有單位，每單位 Laplace 維度 ≤ jt_unit_max
#   類 2：一層交叉：潛在變數分成消去側 P 和保留側 I，每條隨機列在每一側最多碰一塊，P 每塊 ≤ jt_elim_max 維，
#         I 在每個連通元件裡合計 ≤ jt_retain_max 維，而且只有一個元件
#   類 3：巢套：同類 2，但有多個連通元件（每個元件是一個頂層群集）
#   類 4：其他（奇數環、一列碰同一側兩塊、超過上限），會走一般 Laplace
# 判準只讀 IR（unit_labels 只用 ir$def、ir$row_stoch、ir$edges），不建引擎。

# 類 1 的單位上限和 torch_laplace_prog 的塊路徑一致（torch_laplace_prog.R:71 的 16）；torch_elgm 的上限是 8
jt_unit_max <- 16L
jt_elim_max <- 8L
jt_retain_max <- 500L
# torch_elgm 接受的族（torch_elgm.R:10 的 elgm_fams），用 IR 的分配名稱寫（連結函數由建構器再查）
jt_elgm_ir_fams <- c("dnorm", "dbern", "dbin", "dordlogit", "dcat")

jt_class_result <- function(class, reason, ...) {
  structure(c(list(class = as.integer(class), reason = reason), list(...)), class = "jt_class")
}

# 每個潛在元素都屬於某個單位
jt_owned <- function(ul) !anyNA(ul$elem_unit) && all(ul$elem_unit <= ul$n_unit)

# 一組變數的單位（快取：同一組變數只算一次）
jt_ul_cache <- function(ir, idx) {
  cache <- new.env(parent = emptyenv())
  function(vars, marg = character()) {
    key <- paste(c(sort(vars), "|", sort(marg)), collapse = ",")
    if (is.null(cache[[key]])) cache[[key]] <- unit_labels(ir, vars, marg, idx[vars])
    cache[[key]]
  }
}

# 試一個分法：P 消去、I 保留。回傳 NULL 表示不合，否則回傳大小與元件數
jt_try_split <- function(ir, ul_of, p_vars, i_vars) {
  ul_p <- ul_of(p_vars)
  ul_i <- ul_of(i_vars)
  if (!jt_owned(ul_p) || !jt_owned(ul_i)) return(list(ok = FALSE, why = "some latent elements belong to no unit"))
  dim_p <- tabulate(ul_p$elem_unit, ul_p$n_unit)
  dim_i <- tabulate(ul_i$elem_unit, ul_i$n_unit)
  stoch <- which(ir$row_stoch)
  gp <- ul_p$unit_gid[stoch]
  gi <- ul_i$unit_gid[stoch]
  both <- !is.na(gp) & !is.na(gi)
  if (!any(both)) return(list(ok = FALSE, why = "no row couples the two sides"))
  # 連通元件：P 塊編號 1..n_p，I 塊編號 n_p + 1..
  n_p <- ul_p$n_unit
  n_i <- ul_i$n_unit
  parent <- seq_len(n_p + n_i)
  find <- function(x) {
    while (parent[x] != x) x <- parent[x]
    x
  }
  e <- unique(cbind(gp[both], n_p + gi[both]))
  for (j in seq_len(nrow(e))) {
    ra <- find(e[j, 1])
    rb <- find(e[j, 2])
    if (ra != rb) parent[rb] <- ra
  }
  root_i <- vapply(n_p + seq_len(n_i), find, numeric(1))
  m_comp <- tapply(dim_i, root_i, sum)
  n_comp <- length(m_comp)
  list(ok = max(dim_p) <= jt_elim_max && max(m_comp) <= jt_retain_max,
    why = sprintf("eliminated side: largest block %d (limit %d); retained side: largest component %d (limit %d)",
      max(dim_p), jt_elim_max, max(m_comp), jt_retain_max),
    p_vars = p_vars, i_vars = i_vars, n_p = n_p, n_i = n_i, max_p_dim = max(dim_p), sum_p = sum(dim_p),
    max_i_comp = as.integer(max(m_comp)), n_comp = n_comp)
}

# 分類。ir 要有 layer（jaba_torch_program() 或 jaba_build() 的 IR）
jt_classify <- function(ir, idx = ir$layer$idx) {
  lay <- ir$layer$vars
  if (is.null(lay)) return(jt_class_result(NA, "the IR has no layer information"))
  rnd <- lay$random %||% character()
  sr <- lay$sr %||% character()
  marg <- lay$marginalize %||% character()
  k_lap <- sum(lengths(idx[rnd]))
  info <- list(k_lap = as.integer(k_lap), n_random = length(rnd), n_sr = length(sr), n_marg = length(marg))
  if (length(c(rnd, sr, marg)) == 0L) {
    return(do.call(jt_class_result, c(list(0L, "no laplace(), integrate() or enumerate() variables"), info)))
  }
  ul_of <- jt_ul_cache(ir, idx)
  cont <- c(rnd, sr)
  ul_all <- ul_of(cont, marg)
  # 每單位的 Laplace 維度和求積維度（元素依 cont 的順序排）
  n_el <- lengths(idx[cont])
  is_rnd_el <- rep(cont %in% rnd, n_el)
  lap_dim <- if (length(rnd) > 0L) tabulate(ul_all$elem_unit[is_rnd_el], ul_all$n_unit) else 0L
  ul_sr <- if (length(sr) > 0L) ul_of(sr, marg) else NULL
  sr_dims <- if (!is.null(ul_sr) && jt_owned(ul_sr)) tabulate(ul_sr$elem_unit, ul_sr$n_unit) else integer()
  info$max_sr_dim <- if (length(sr_dims)) max(sr_dims) else 0L
  info$quad_ok <- length(sr) == 0L || (length(sr_dims) > 0L && length(unique(sr_dims)) == 1L && max(sr_dims) <= 6L)
  owned_all <- jt_owned(ul_all)
  info$n_unit <- ul_all$n_unit
  info$max_lap_dim <- if (owned_all && length(rnd) > 0L) max(lap_dim) else NA_integer_
  # 類 1：laplace 加 integrate 時，Laplace 單位要和全部潛在變數的單位一樣（torch_laplace_prog.R:72 到 76）
  same_units <- length(rnd) == 0L || length(sr) == 0L || identical(ul_of(rnd)$n_unit, ul_all$n_unit)
  if (owned_all && same_units && (length(rnd) == 0L || max(lap_dim) <= jt_unit_max)) {
    info$elgm_static <- jt_elgm_static(ir, lay, rnd, sr, marg, lap_dim, ul_all)
    return(do.call(jt_class_result, c(list(1L, sprintf("%d independent units", ul_all$n_unit)), info)))
  }
  if (length(rnd) == 0L) {
    return(do.call(jt_class_result, c(list(4L, "integrate()/enumerate() elements without independent units"), info)))
  }
  # 類 2、3：分成消去側和保留側。有 integrate() 時消去側就是 integrate() 那一側（torch_laplace_quad 的 Louis）
  splits <- if (length(sr) > 0L) {
    list(list(p = sr, i = rnd))
  } else if (length(rnd) >= 2L && length(rnd) <= 10L) {
    sub <- unlist(lapply(seq_len(length(rnd) - 1L), \(k) utils::combn(rnd, k, simplify = FALSE)), recursive = FALSE)
    lapply(sub, \(p) list(p = p, i = setdiff(rnd, p)))
  } else {
    list()
  }
  best <- NULL
  why <- if (length(splits) == 0L) "a single laplace() variable whose elements form one large unit" else character()
  for (s in splits) {
    r <- tryCatch(jt_try_split(ir, ul_of, s$p, s$i), error = function(e) list(ok = FALSE, why = conditionMessage(e)))
    if (!isTRUE(r$ok)) {
      why <- c(why, sprintf("[%s | %s] %s", paste(s$p, collapse = ","), paste(s$i, collapse = ","), r$why))
      next
    }
    if (is.null(best) || r$sum_p > best$sum_p || (r$sum_p == best$sum_p && r$max_i_comp < best$max_i_comp)) best <- r
  }
  if (is.null(best)) {
    info$over_limit <- k_lap > getOption("jaba.torch.generic_laplace_max_dim", jt_retain_max)
    return(do.call(jt_class_result, c(list(4L, paste(unique(why), collapse = "; ")), info)))
  }
  info[c("p_vars", "i_vars", "max_p_dim", "max_i_comp", "n_comp")] <- best[c("p_vars", "i_vars", "max_p_dim",
    "max_i_comp", "n_comp")]
  cls <- if (best$n_comp == 1L) 2L else 3L
  do.call(jt_class_result, c(list(cls, sprintf("eliminate %s (blocks <= %d dims), keep %s (%d component%s, largest %d dims)",
    paste(best$p_vars, collapse = ","), best$max_p_dim, paste(best$i_vars, collapse = ","), best$n_comp,
    if (best$n_comp == 1L) "" else "s", best$max_i_comp)), info))
}

# torch_elgm 的靜態條件：只有 laplace()、變換只有 identity 和 log、每單位 ≤ 8 維、單位裡的隨機列的族在 elgm 的族裡
jt_elgm_static <- function(ir, lay, rnd, sr, marg, lap_dim, ul_all) {
  if (length(rnd) == 0L || length(sr) > 0L || length(marg) > 0L) return(FALSE)
  if (max(lap_dim) > jt_elim_max) return(FALSE)
  kinds <- vapply(ir$layer$transform %||% list(), \(x) x$kind, character(1))
  if (any(!kinds %in% c("identity", "log"))) return(FALSE)
  rows <- which(ir$row_stoch & !is.na(ul_all$unit_gid))
  dists <- unique(vapply(unique(ir$row_decl[rows]), \(k) ir$decls[[k]]$dist %||% "", character(1)))
  all(dists %in% jt_elgm_ir_fams)
}

# 分類失敗時不影響擬合（A1 不改行為）：回傳「分不了類」和原因
jt_classify_safe <- function(ir) {
  tryCatch(jt_classify(ir), error = function(e) jt_class_result(NA, paste("unclassifiable:", conditionMessage(e))))
}
