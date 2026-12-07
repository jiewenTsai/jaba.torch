// 熱點迴圈墊片：載入 newton.pt2；資料快取在 C++，每次傳 a、b，回傳 Laplace 值與 theta
#include <torch/csrc/inductor/aoti_package/model_package_loader.h>
#include <ATen/ATen.h>
#include <memory>
#include <vector>
#include <Rcpp.h>

static std::unique_ptr<torch::inductor::AOTIModelPackageLoader> nl;
static at::Tensor yt, th0;

// [[Rcpp::export]]
void nt_load(std::string path, Rcpp::NumericMatrix y) {
  nl = std::make_unique<torch::inductor::AOTIModelPackageLoader>(path);
  auto opt = at::TensorOptions().dtype(at::kDouble);
  yt = at::from_blob(y.begin(), {y.ncol(), y.nrow()}, opt).t().contiguous().clone();
  th0 = at::zeros({y.nrow(), 2}, opt);
}

// [[Rcpp::export]]
Rcpp::List nt_run(Rcpp::NumericMatrix a, Rcpp::NumericVector b) {
  auto opt = at::TensorOptions().dtype(at::kDouble);
  at::Tensor at_a = at::from_blob(a.begin(), {a.ncol(), a.nrow()}, opt).t().contiguous().clone();
  at::Tensor at_b = at::from_blob(b.begin(), {b.size()}, opt).clone();
  std::vector<at::Tensor> out = nl->run({th0, yt, at_a, at_b});
  at::Tensor th = out[0].contiguous();
  return Rcpp::List::create(Rcpp::Named("lap") = out[1].item<double>(),
                            Rcpp::Named("th1") = th.select(1, 0).sum().item<double>());
}
