#!/usr/bin/env Rscript
# Linux / macOS 環境一鍵安裝最新 GitHub 版生態系套件：
#   jaba.ir, lumos, jaba.torch, jaba (+ torch, anvl / pjrt / stablehlo)
#
# 用法：
#   export GITHUB_PAT="ghp_xxxxxxxxxxxx"   # jaba 為私人倉庫，需要 PAT
#   Rscript setup_packages.R
#   Rscript setup_packages.R --skip-anvl   # 若只需測 RTMB 與 jaba.torch，略過 anvl

args <- commandArgs(trailingOnly = TRUE)
skip_anvl <- "--skip-anvl" %in% args

options(repos = c(CRAN = "https://cloud.r-project.org"))
options(timeout = max(600, getOption("timeout", 60)))

if (!requireNamespace("remotes", quietly = TRUE)) {
  install.packages("remotes")
}

cat("=== 1. 從 GitHub 安裝最新版 jaba.ir / lumos / jaba.torch / jaba ===\n")
gh_pkgs <- c(
  "jiewenTsai/jaba.ir",
  "jiewenTsai/lumos",
  "jiewenTsai/jaba.torch",
  "jiewenTsai/jaba"
)

for (repo in gh_pkgs) {
  cat(sprintf("\n--> Installing %s ...\n", repo))
  ok <- tryCatch({
    remotes::install_github(repo, upgrade = "never", force = TRUE)
    TRUE
  }, error = function(e) {
    cat(sprintf("ERROR installing %s: %s\n", repo, conditionMessage(e)))
    if (grepl("jiewenTsai/jaba$", repo) && !nzchar(Sys.getenv("GITHUB_PAT"))) {
      cat("HINT: jiewenTsai/jaba 為私人倉庫，請先設定環境變數 GITHUB_PAT 後重試。\n")
    }
    FALSE
  })
  if (!ok) quit(status = 1L)
}

cat("\n=== 2. 檢查 libtorch 二進位檔 ===\n")
if (requireNamespace("torch", quietly = TRUE) && !torch::torch_is_installed()) {
  cat("--> Downloading libtorch via torch::install_torch() ...\n")
  torch::install_torch()
} else {
  cat("--> libtorch 已就緒。\n")
}

if (!skip_anvl) {
  cat("\n=== 3. 安裝選配 anvl / stablehlo / pjrt 與 PJRT CPU 外掛 ===\n")
  if (!nzchar(Sys.which("protoc"))) {
    cat("WARNING: 找不到 `protoc`。Linux 請先安裝 protobuf 開發套件：\n")
    cat("  Ubuntu/Debian: sudo apt-get install -y libprotobuf-dev protobuf-compiler\n")
    cat("  RHEL/Fedora:   sudo dnf install -y protobuf-devel protobuf-compiler\n")
  }
  ver_anvl <- jaba::jaba_install_anvl()
  print(ver_anvl)
}

cat("\n=== 4. 已安裝套件版本與 Git SHA 總覽 ===\n")
check_pkgs <- c("jaba.ir", "lumos", "jaba.torch", "jaba", "RTMB", "TMB", "torch", "anvl", "pjrt", "stablehlo")
for (p in check_pkgs) {
  if (requireNamespace(p, quietly = TRUE)) {
    desc <- utils::packageDescription(p)
    sha <- if (!is.null(desc$RemoteSha)) substr(desc$RemoteSha, 1L, 8L) else "-"
    cat(sprintf("  %-12s %-12s (sha: %s)\n", p, as.character(utils::packageVersion(p)), sha))
  } else {
    cat(sprintf("  %-12s [未安裝]\n", p))
  }
}
cat("\n完成！接著可執行：Rscript run_bench.R\n")
