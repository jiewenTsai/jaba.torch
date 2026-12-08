# Extraction Spec: Standalone `jaba.ir` Package (`to-rtmb` & `to-torch`)

**Status**: Dual-backend contract defined in `R/ir_contract.R` and verified by `tests/testthat/test-layer1-contract.R`.  
**Target**: Standalone GitHub repository `jiewenTsai/jaba.ir`, shared by `jaba` (`to-rtmb`) and `jaba.torch` (`to-torch`).

---

## 1. File Manifest
- Frontend & Graph / Layer IR: `R/dsl.R`, `R/ir.R`, `R/ir_layer.R`, `R/transform.R`, `R/unit.R` (unit labeling & graph partitioning).
- Dual-Backend Lowering & Contract:
  - `R/ir_contract.R` (`ir_validate()`, `ir_to_rtmb()`, `ir_to_torch()`)
  - `R/torch_ir_lower.R` (`ir_lower_linear()`, `ir_lower_scale()`, `ir_lower_x()`)
  - Pure-IR helpers from `R/torch_core.R`: `torch_prepare()`, `torch_layout()`, `torch_ir_check_transforms()`, `torch_ir_phi_spec()`, `torch_ir_unpack_phi()`, `torch_ir_apply_det()`.

## 2. Exported API
- `jaba_model()`, `ir_validate()`, `ir_to_rtmb()`, `ir_to_torch()`
- `torch_ir_phi_spec()`, `torch_ir_unpack_phi()`, `torch_ir_apply_det()`
- `ir_lower_linear()`, `ir_lower_scale()`, `ir_lower_x()`

## 3. Extraction Checklist
1. Create GitHub repo `jiewenTsai/jaba.ir` with `Imports: Matrix, stats, utils` and `Suggests: RTMB, torch, testthat`.
2. Move frontend/IR files + `R/ir_contract.R` + `R/torch_ir_lower.R` into `jaba.ir` (keeping `torch` optional in `ir_to_torch()` when `jaba` only uses `ir_to_rtmb()`).
3. Run `R CMD check` on `jaba.ir` (`to-rtmb` & `to-torch` contract tests).
4. Point both `jaba` and `jaba.torch` `DESCRIPTION` `Imports:` to `jaba.ir`.
