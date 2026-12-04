#include "rocm_ops.hpp"
#include "moe_c_activation.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  MOE_C_ACTIVATION_PYBIND;
  m.def("moe_c_silu_and_mul_quant_fp8", &moe_c_activation_silu_and_mul_quant_fp8,
        py::arg("out_fp8"), py::arg("out_scale"), py::arg("input"));
}
