#include <torch/torch.h>
#include <iostream>
using namespace torch::autograd;
// f(x) = sum(x^3), backward written with differentiable ops
struct Cube : public Function<Cube> {
  static torch::Tensor forward(AutogradContext* ctx, torch::Tensor x) {
    ctx->save_for_backward({x});
    return x.pow(3);
  }
  static variable_list backward(AutogradContext* ctx, variable_list go) {
    auto x = ctx->get_saved_variables()[0];
    return {go[0] * 3 * x.pow(2)};
  }
};
// same but backward detaches (no double backward)
struct CubeNo : public Function<CubeNo> {
  static torch::Tensor forward(AutogradContext* ctx, torch::Tensor x) {
    ctx->save_for_backward({x});
    return x.pow(3);
  }
  static variable_list backward(AutogradContext* ctx, variable_list go) {
    auto x = ctx->get_saved_variables()[0].detach();
    return {(go[0] * 3 * x.pow(2)).detach()};
  }
};
int main() {
  auto x = torch::tensor({0.5, 1.5, -2.0}, torch::dtype(torch::kFloat64)).requires_grad_(true);
  auto y = Cube::apply(x).sum();
  auto g = torch::autograd::grad({y}, {x}, {}, true, true)[0];
  auto h = torch::autograd::grad({g.sum()}, {x})[0];
  std::cout << "g " << g << "\nh(diag 6x) " << h << "\n";
  auto y2 = CubeNo::apply(x).sum();
  auto g2 = torch::autograd::grad({y2}, {x}, {}, true, true)[0];
  std::cout << "g2 requires_grad " << g2.requires_grad() << "\n";
  try { auto h2 = torch::autograd::grad({g2.sum()}, {x})[0]; std::cout << "h2 " << h2 << "\n"; }
  catch (const std::exception& e) { std::cout << "h2 error: " << std::string(e.what()).substr(0, 120) << "\n"; }
  return 0;
}
