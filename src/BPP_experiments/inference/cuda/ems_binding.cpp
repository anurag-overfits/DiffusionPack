// pybind11 glue for the EMS projection kernel (see ems_project.cu).
#include <torch/extension.h>

#include <vector>

std::vector<torch::Tensor> ems_project_cuda(torch::Tensor cents, torch::Tensor dims);

std::vector<torch::Tensor> stabilize_cuda(torch::Tensor cents, torch::Tensor dims, torch::Tensor placed, torch::Tensor immovable,
                                          int64_t iters, double xy_tol, double thr);

std::vector<torch::Tensor> ca_free_cuda(torch::Tensor cents, torch::Tensor dims, torch::Tensor fixed,
                                        torch::Tensor placed, torch::Tensor ems_min, torch::Tensor ems_max,
                                        torch::Tensor ems_n);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("ems_project", &ems_project_cuda,
          "Greedy EMS projection on the GPU; returns (centroids, placed, overflow)");
    m.def("stabilize", &stabilize_cuda,
          "Stabilization rounds 0..iters per row; returns (centroids, placed, support, unstable) per round");
    m.def("ca_free", &ca_free_cuda,
          "Free phase of constraint-aware P_C (float64) from a given state; returns (fixed, placed, overflow)");
}
