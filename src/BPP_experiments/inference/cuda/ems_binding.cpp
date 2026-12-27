// pybind11 glue for the EMS projection kernel (see ems_project.cu).
#include <torch/extension.h>

#include <vector>

std::vector<torch::Tensor> ems_project_cuda(torch::Tensor cents, torch::Tensor dims);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("ems_project", &ems_project_cuda,
          "Greedy EMS projection on the GPU; returns (centroids, placed, overflow)");
}
