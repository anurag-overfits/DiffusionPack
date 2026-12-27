// Stabilization (pipeline.stabilize, plain / no immovable cuboids) as one CUDA kernel.
//
// Mirrors, in float32 and with the same operation order:
//   drop    : projections.resolve_support_and_project_vectorized   (Jacobi update from the old z's)
//   support : metrics.calculate_support_area_metric(...)[1]        (percentage_support)
//   loop    : pipeline.stabilize  (up to `iters` rounds of "remove < 60 % supported, drop again")
// `immovable` (constraint-aware variant) cuboids are never dropped or removed; `discard` is derived on the host.
//
// pipeline.stabilize breaks out of its loop only when NO row of the whole batch is unstable, so a row
// that is already stable still receives the extra drop passes of its neighbours.  To stay equal to it
// each row records its state after every round (t = 0..iters) plus "was I unstable at round t";
// the host side then picks the shared stopping round K with a few tiny tensor ops (no host sync).
//
// One block per row, one thread per cuboid (N <= 64).  Compiled with --fmad=false.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace {

constexpr int NMAX = 64;
constexpr int NSTATES = 6;  // rounds 0..5 (iters <= 5)

constexpr float Z_TOL = static_cast<float>(1e-6);   // resolve_support... z_tol
constexpr float ISCLOSE_RTOL = static_cast<float>(1e-5);
constexpr float SUPPORT_ATOL = static_cast<float>(1e-3);

__device__ __forceinline__ float clamp0(float v) { return v < 0.f ? 0.f : v; }

// torch.isclose(a, b, rtol=1e-5, atol=SUPPORT_ATOL) for float32: a == b || |a-b| <= atol + |rtol*b|
__device__ __forceinline__ bool isclose_f(float a, float b, float atol) {
    if (a == b) return true;
    const float err = fabsf(a - b);
    return isfinite(err) && err <= (atol + fabsf(ISCLOSE_RTOL * b));
}

// Reproduces torch's CUDA `sum(dim=1)` of a contiguous (R, N) float32 tensor with N <= 64 (Reduce.cuh):
// P = block width chosen from (N, R); lane t adds x[t], x[t+P], x[t+2P], x[t+3P] (tail accumulators, then
// combined left to right), lanes are folded by shared-memory halving down to 32, then by warp shuffles
// with offsets 1, 2, 4, ... .  Verified bit-exact against torch for many (N, R) on a T4.
__device__ float torch_cuda_sum(const float* a, int N, int P) {
    float L[NMAX];
    for (int t = 0; t < P; ++t) {
        const float v0 = 0.f + (t < N ? a[t] : 0.f);
        const float v1 = 0.f + (t + P < N ? a[t + P] : 0.f);
        const float v2 = 0.f + (t + 2 * P < N ? a[t + 2 * P] : 0.f);
        const float v3 = 0.f + (t + 3 * P < N ? a[t + 3 * P] : 0.f);
        L[t] = ((v0 + v1) + v2) + v3;
    }
    int dim = P;
    if (dim > 32) {
        for (int off = dim / 2; off >= 32; off >>= 1)
            for (int t = 0; t < off; ++t)
                if (t + off < P) L[t] = L[t] + L[t + off];
        dim = 32;
    }
    for (int off = 1; off < dim; off <<= 1)
        for (int t = 0; t < P; ++t)
            if (t + off < P) L[t] = L[t] + L[t + off];
    return L[0];
}

__global__ void __launch_bounds__(NMAX)
stabilize_kernel(const float* __restrict__ cents, const float* __restrict__ dims,
                 const uint8_t* __restrict__ placed0, const uint8_t* __restrict__ immovable, float* __restrict__ Cs,
                 uint8_t* __restrict__ Ps, float* __restrict__ Ss, uint8_t* __restrict__ U,
                 int N, int iters, float xy_tol, float thr, int P) {
    const int row = blockIdx.x;
    const int i = threadIdx.x;
    const bool act = i < N;

    __shared__ float s_c[NMAX * 3], s_d[NMAX * 3];
    __shared__ uint8_t s_p[NMAX];
    __shared__ uint8_t s_imm[NMAX];
    __shared__ float s_sup[NMAX];

    if (act) {
        for (int a = 0; a < 3; ++a) {
            s_c[i * 3 + a] = cents[((size_t)row * N + i) * 3 + a];
            s_d[i * 3 + a] = dims[((size_t)row * N + i) * 3 + a];
        }
        s_p[i] = placed0[(size_t)row * N + i];
        s_imm[i] = immovable[(size_t)row * N + i] & s_p[i];  // torch: immovable & placed_mask (initial)
    }
    __syncthreads();

    // ---- one "drop" pass: z_i <- max top of supporting boxes below (or 0) + dz_i / 2 ------------
    auto drop = [&]() {
        float new_z = 0.f;
        if (act && s_p[i]) {
            const float hxi = s_d[i * 3 + 0] / 2.0f, hyi = s_d[i * 3 + 1] / 2.0f, hzi = s_d[i * 3 + 2] / 2.0f;
            const float mnx = s_c[i * 3 + 0] - hxi, mxx = s_c[i * 3 + 0] + hxi;
            const float mny = s_c[i * 3 + 1] - hyi, mxy = s_c[i * 3 + 1] + hyi;
            const float bottom = s_c[i * 3 + 2] - hzi;
            float best = -1e9f;
            for (int j = 0; j < N; ++j) {
                if (!s_p[j]) continue;
                const float hxj = s_d[j * 3 + 0] / 2.0f, hyj = s_d[j * 3 + 1] / 2.0f, hzj = s_d[j * 3 + 2] / 2.0f;
                const float xo = clamp0(fminf(mxx, s_c[j * 3 + 0] + hxj) - fmaxf(mnx, s_c[j * 3 + 0] - hxj));
                const float yo = clamp0(fminf(mxy, s_c[j * 3 + 1] + hyj) - fmaxf(mny, s_c[j * 3 + 1] - hyj));
                const float top = s_c[j * 3 + 2] + hzj;
                if (xo >= xy_tol && yo >= xy_tol && top <= (bottom + Z_TOL)) best = fmaxf(best, top);
            }
            if (best < -1e8f) best = 0.f;
            new_z = best + s_d[i * 3 + 2] / 2.0f;
        }
        __syncthreads();  // everyone has read the old z's
        if (act && s_p[i] && !s_imm[i]) s_c[i * 3 + 2] = new_z;  // immovable cuboids keep their pose
        __syncthreads();
    };

    // ---- percentage of the base supported by other cuboids' tops (or the ground) -----------------
    auto support = [&]() {
        float pct = -1.f;
        if (act && s_p[i]) {
            const float hxi = s_d[i * 3 + 0] / 2.0f, hyi = s_d[i * 3 + 1] / 2.0f, hzi = s_d[i * 3 + 2] / 2.0f;
            const float xi_min = s_c[i * 3 + 0] - hxi, xi_max = s_c[i * 3 + 0] + hxi;
            const float yi_min = s_c[i * 3 + 1] - hyi, yi_max = s_c[i * 3 + 1] + hyi;
            const float bz = s_c[i * 3 + 2] - hzi;
            const bool ground = isclose_f(bz, 0.f, SUPPORT_ATOL);
            float area_v[NMAX];
            for (int j = 0; j < N; ++j) {
                float area;
                if (j == i && ground) {
                    area = (xi_max - xi_min) * (yi_max - yi_min);
                } else {
                    const float hxj = s_d[j * 3 + 0] / 2.0f, hyj = s_d[j * 3 + 1] / 2.0f, hzj = s_d[j * 3 + 2] / 2.0f;
                    const float top = s_c[j * 3 + 2] + hzj;
                    const float zal = (s_p[j] && isclose_f(bz, top, SUPPORT_ATOL)) ? 1.f : 0.f;
                    const float xo = clamp0(fminf(xi_max, s_c[j * 3 + 0] + hxj) - fmaxf(xi_min, s_c[j * 3 + 0] - hxj));
                    const float yo = clamp0(fminf(yi_max, s_c[j * 3 + 1] + hyj) - fmaxf(yi_min, s_c[j * 3 + 1] - hyj));
                    area = xo * yo * zal;
                }
                area_v[j] = area;
            }
            pct = torch_cuda_sum(area_v, N, P) / (s_d[i * 3 + 0] * s_d[i * 3 + 1]);
        }
        __syncthreads();
        if (act) s_sup[i] = pct;
        __syncthreads();
    };

    drop();
    support();

    for (int t = 0; t <= iters; ++t) {
        if (act) {  // record state t
            const size_t base = ((size_t)row * NSTATES + t);
            for (int a = 0; a < 3; ++a) Cs[(base * N + i) * 3 + a] = s_c[i * 3 + a];
            Ps[base * N + i] = s_p[i];
            Ss[base * N + i] = s_sup[i];
        }
        if (t == iters) break;
        const bool u = act && s_p[i] && !s_imm[i] && (s_sup[i] < thr);
        const int any = __syncthreads_or(u ? 1 : 0);
        if (i == 0) U[(size_t)row * (NSTATES - 1) + t] = any ? 1 : 0;
        if (u) s_p[i] = 0;
        __syncthreads();
        drop();
        support();
    }
}

}  // namespace

std::vector<torch::Tensor> stabilize_cuda(torch::Tensor cents, torch::Tensor dims, torch::Tensor placed, torch::Tensor immovable,
                                          int64_t iters, double xy_tol, double thr) {
    TORCH_CHECK(cents.is_cuda() && dims.is_cuda() && placed.is_cuda() && immovable.is_cuda(), "stabilize: CUDA tensors required");
    TORCH_CHECK(cents.scalar_type() == torch::kFloat32 && dims.scalar_type() == torch::kFloat32,
                "stabilize: float32 required");
    TORCH_CHECK(placed.scalar_type() == torch::kBool && immovable.scalar_type() == torch::kBool,
                "stabilize: bool placed / immovable masks required");
    TORCH_CHECK(immovable.sizes() == placed.sizes(), "stabilize: immovable must match placed (R, N)");
    TORCH_CHECK(cents.dim() == 3 && cents.sizes() == dims.sizes() && cents.size(2) == 3,
                "stabilize: expected (R, N, 3)");
    const int64_t R = cents.size(0);
    const int N = static_cast<int>(cents.size(1));
    TORCH_CHECK(N <= NMAX, "stabilize: N must be <= ", NMAX);
    // torch's sum(dim=1) block width for an (R, N) float tensor (Reduce.cuh setReduceConfig)
    auto last_pow2 = [](int64_t n) { int64_t p = 1; while (p * 2 <= n) p *= 2; return p; };
    const int64_t max_thr = 512;
    const int64_t d0 = N < max_thr ? last_pow2(N) : max_thr, d1 = R < max_thr ? last_pow2(R) : max_thr;
    int64_t bw = std::min<int64_t>(d0, 32);
    const int64_t bh = std::min<int64_t>(d1, max_thr / bw);
    bw = std::min<int64_t>(d0, max_thr / bh);
    TORCH_CHECK(iters >= 0 && iters <= NSTATES - 1, "stabilize: iters must be in [0, 5]");
    cents = cents.contiguous();
    dims = dims.contiguous();
    placed = placed.contiguous();
    immovable = immovable.contiguous();
    auto Cs = torch::zeros({R, NSTATES, N, 3}, cents.options());
    auto Ps = torch::zeros({R, NSTATES, N}, cents.options().dtype(torch::kBool));
    auto Ss = torch::zeros({R, NSTATES, N}, cents.options());
    auto U = torch::zeros({R, NSTATES - 1}, cents.options().dtype(torch::kBool));
    if (R == 0) return {Cs, Ps, Ss, U};
    auto stream = c10::cuda::getCurrentCUDAStream();
    stabilize_kernel<<<static_cast<unsigned>(R), NMAX, 0, stream.stream()>>>(
        cents.data_ptr<float>(), dims.data_ptr<float>(), reinterpret_cast<const uint8_t*>(placed.data_ptr<bool>()),
        reinterpret_cast<const uint8_t*>(immovable.data_ptr<bool>()),
        Cs.data_ptr<float>(), reinterpret_cast<uint8_t*>(Ps.data_ptr<bool>()), Ss.data_ptr<float>(),
        reinterpret_cast<uint8_t*>(U.data_ptr<bool>()), N, static_cast<int>(iters), static_cast<float>(xy_tol),
        static_cast<float>(thr), static_cast<int>(bw));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {Cs, Ps, Ss, U};
}
