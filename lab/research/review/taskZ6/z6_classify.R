# Z6: classify golden cases against the single ELGM template (manual verdicts per distinct model)
d <- read.csv("z6_models.csv")
k <- read.csv("z6_distinct_nonD1.csv")
v <- function(ids, verdict, reason, ext = "") data.frame(id = strsplit(ids, " ")[[1]], verdict = verdict, reason = reason, ext = ext)
man <- rbind(
  # ---- D1 scope (87) ----
  v("g024 g025 g026 g027 g028 g029 g043 g065 g097 g098 g408", "能", "logit 二元 GLMM 隨機截距（單位 = 群組）"),
  v("g219 g220 g386 g387 g393 g394", "能", "常態隨機截距"),
  v("g235 g286 g290", "能", "二因子常態，負荷 = 參數 × 固定指標"),
  v("g236 g237 g238 g287 g288 g291 g292", "能", "二因子，eta2 平均含 beta·eta1（結構路徑進 Σ）"),
  v("g243 g301", "能", "Rasch 型常態，θ 尺度參數"),
  v(paste(sprintf("g%03d", c(244:284, 302:313)), collapse = " "), "能", "θ 平均含共變量 beta·x"),
  v("g318", "能", "累積 logit 序位 GLMM"),
  v("g319", "能", "LLTM：ν = Q[item,]·eta 寫成固定效果"),
  v("g015 g016 g023", "要擴充", "二項（n 次試驗）", "binomial"),
  # ---- d >= 1, in template ----
  v("g001 g002 g012 g037 g049 g059 g061 g066 g068 g076 g077 g102 g159 g168 g217 g221 g231 g239 g356 g360 g345 g346", "能", "一維 IRT（Rasch/2PL/probit）"),
  v("g005 g006 g041 g191 g192", "能", "MIRT、bifactor 型（固定負荷結構）"),
  v("g050 g130 g353 g365 g388 g396 g404 g418 g423 g153", "能", "GLMM 或常態隨機截距（g153 殘差 sd 是資料；g365 另有無資料的 z，邊際化後是常數）"),
  v("g422 g426 g014 g407", "能", "隨機截距加斜率：列層級負荷取資料 x（g014、g407 用 Σ 的 Cholesky）"),
  v("g008 g334 g349 g350 g417 g361 g385", "能", "CFA、多因子，Σ 由 Cholesky 或相關參數化（g385 多群組）"),
  v("g373", "能", "群組層 3 維潛在（w、u0、u1），u1 平均依 w（結構路徑）"),
  v("g225", "能", "Poisson 潛在成長，負荷 = 參數 × 時間"),
  v("g080 g081", "能", "Poisson 因子模式"),
  v("g082 g083 g332", "能", "名目反應（NRM）"),
  v("g336 g341 g342 g343", "能", "GRM、PCM、GPCM"),
  v("g383", "能", "序位 GLMM"),
  v("g324 g326 g327 g329", "能", "作答時間加正確性聯合模式（對數常態 RT，g327 設限）"),
  v("g285 g289 g293", "能", "同 D1 的 cut 模式（只差 cut 的 SE 種類或回饋）"),
  # ---- mixtures ----
  v("g003 g004 g053 g035 g063 g064 g200 g222 g390 g344 g372 g038 g328 g160", "能", "潛在類別、常態混合、混合 IRT、成長混合"),
  v("g162 g163 g347 g348", "要擴充", "CDM：類別 = 屬性型態，權重是屬性機率的乘積", "structured_class_weights"),
  v("g371 g315", "要擴充", "類別權重依共變量", "class_weights_covariate"),
  v("g377", "要擴充", "類別權重依共變量，加上零點質量（ZIP）", "class_weights_covariate+zip"),
  # ---- d = 0, in template ----
  v("g010 g013 g017 g018 g019 g020 g034 g036 g042 g044 g051 g052 g054 g056 g060 g071 g072 g073 g078 g087 g088 g091 g092 g093 g096 g101 g113 g114 g119 g120 g121 g125 g126 g132 g136 g047 g138 g142 g152 g156 g199 g204 g210 g216 g229 g230 g320 g333 g335 g352 g357 g370 g374 g376 g379 g380 g381 g392 g397 g398 g399 g421", "能(d=0)", "沒有潛在變數，分配族在清單內"),
  v("g294 g295", "要擴充", "觀測權重（weights）", "weights"),
  # ---- need extension ----
  v("g127 g146 g215 g022 g196", "要擴充", "二項（n 次試驗）", "binomial"),
  v("g089 g090 g095", "要擴充", "cloglog 連結", "cloglog"),
  v("g011 g055", "要擴充", "截斷常態（不是設限）", "truncation"),
  v("g323 g378", "要擴充", "潛在變異依共變量（異質 Σ）", "sigma_covariate"),
  v("g045 g208 g161", "要擴充", "多變量常態反應（殘差共變）", "mvn_response"),
  v("g198", "要擴充", "同一模式有兩種單位（IRT 加 Poisson-常態）", "multi_unit_type"),
  # ---- out ----
  v("g039 g100 x001 x002 g330 g338", "不能", "交叉隨機效果（題目 × 人）"),
  v("g040 g189 g232 g233 g234 g240 g241 g242 g300 g339 g340 g359 g223 g157", "不能", "兩層巢套（學校 → 人）"),
  v("g007", "不能", "AR(1) 時間序列（遞迴、150 維）"),
  v("g194 g395", "不能", "潛在變數非常態（logistic、截斷常態）"),
  v("g325", "不能", "shash 作答時間"),
  v("g115 g116 g117 g118 g122 g123 g155 g321 g124 g316 g317 g133 g331 g134 g135 g337 g314 g322", "不能", "分配族不在清單（gamma、inverse gamma、t、logistic、負二項、ALD、shash、beta、ZIP）"),
  v("g009 g201 g202 g154", "不能", "自訂函數或 loglik"),
  v("g057 g175", "不能", "離散全域參數（變點）")
)
stopifnot(!anyDuplicated(man$id))
# expand distinct non-D1 representatives to their clones
mem <- do.call(rbind, lapply(seq_len(nrow(k)), function(i) data.frame(id = strsplit(k$ids[i], ",")[[1]], rep = k$id[i])))
d1 <- d$id[d$scope %in% "D1"]
mem <- rbind(mem, data.frame(id = d1, rep = d1))
mem$verdict <- man$verdict[match(mem$rep, man$id)]
mem$reason <- man$reason[match(mem$rep, man$id)]
mem$ext <- man$ext[match(mem$rep, man$id)]
miss <- mem$rep[is.na(mem$verdict)]
if (length(miss)) stop("unclassified: ", paste(unique(miss), collapse = " "))
mem$scope <- ifelse(mem$id %in% d1, "D1", "other")
mem <- mem[order(mem$id), ]
write.csv(mem, "z6_verdicts.csv", row.names = FALSE)
cat("total", nrow(mem), "\n")
tab <- function(x) print(addmargins(table(x$verdict)))
cat("== D1 87\n"); tab(mem[mem$scope == "D1", ])
cat("== all\n"); tab(mem)
cat("== all, ext needed\n"); print(sort(table(mem$ext[mem$verdict == "要擴充"]), decreasing = TRUE))
cat("== all, out reasons\n"); print(sort(table(mem$reason[mem$verdict == "不能"]), decreasing = TRUE))
latent <- mem$verdict != "能(d=0)" & !(mem$rep %in% man$id[man$reason == "沒有潛在變數，分配族在清單內"])
