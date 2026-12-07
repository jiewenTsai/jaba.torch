// R 端墊片：用 R torch 附的 libtorch 2.8 載入 AOTInductor 的 .pt2，資料快取在 C++，每次只傳參數
#include <torch/csrc/inductor/aoti_package/model_package_loader.h>
#include <ATen/ATen.h>
#include <memory>
#include <vector>
#include <Rcpp.h>

static std::unique_ptr<torch::inductor::AOTIModelPackageLoader> loader;
static std::vector<at::Tensor> fixed;   // y, nodes, logw

// [[Rcpp::export]]
void aoti_load(std::string path) {
  loader = std::make_unique<torch::inductor::AOTIModelPackageLoader>(path);
}

// [[Rcpp::export]]
void aoti_set_data(Rcpp::NumericMatrix y, Rcpp::NumericVector nodes, Rcpp::NumericVector logw) {
  auto opt = at::TensorOptions().dtype(at::kDouble);
  // R 是行主序，先依 [J, N] 讀進來再轉置成 [N, J] 並複製成連續記憶體
  at::Tensor yt = at::from_blob(y.begin(), {y.ncol(), y.nrow()}, opt).t().contiguous().clone();
  fixed = {yt,
           at::from_blob(nodes.begin(), {nodes.size()}, opt).clone(),
           at::from_blob(logw.begin(), {logw.size()}, opt).clone()};
}

// [[Rcpp::export]]
Rcpp::List aoti_fngr(Rcpp::NumericVector par) {
  auto opt = at::TensorOptions().dtype(at::kDouble);
  at::Tensor p = at::from_blob(par.begin(), {par.size()}, opt).clone();
  std::vector<at::Tensor> in = {p, fixed[0], fixed[1], fixed[2]};
  std::vector<at::Tensor> out = loader->run(in);
  at::Tensor g = out[1].contiguous();
  Rcpp::NumericVector gr(g.data_ptr<double>(), g.data_ptr<double>() + g.numel());
  return Rcpp::List::create(Rcpp::Named("fn") = out[0].item<double>(), Rcpp::Named("gr") = gr);
}
