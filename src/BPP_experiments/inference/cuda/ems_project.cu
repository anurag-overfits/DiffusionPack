// Greedy EMS projection (paper Alg. 1, plain P_C) as a single CUDA kernel.
//
// One thread block per row (= one candidate layout of one problem instance). The whole N-step
// placement loop runs on the device: no host syncs, no per-step kernel launches.
//
// Bit-exact with ProjectionsThroughEMS (float32):
//   * Same candidate tolerances / arithmetic order as the reference (see ems_trace.py).
//   * Tie-break = lowest flat index  item*E*8 + slot*8 + corner  (slot = position in the EMS list,
//     which is kept in creation order exactly like the reference: delete chosen, append children).
//   * Distance = sqrtf(fma(z,z, fma(y,y, fma(x,x,0)))) -- torch's CPU float32 L2 norm (verified
//     against torch on 4M samples).  Everything else is compiled with --fmad=false so the compiler
//     never fuses the other adds/muls.
//
// Rows whose free-space list would exceed EMAX are flagged in `overflow`; the Python wrapper
// recomputes those rows with the vectorized implementation.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

#include <climits>
#include <cstdint>

namespace {

constexpr int NMAX = 64;     // max items per row
constexpr int EMAX = 256;    // max live free spaces per row
constexpr int THREADS = 128;
constexpr int NWARPS = THREADS / 32;

// float32 copies of the reference's python-float tolerances (torch casts them to float32).
constexpr float FIT_TOL = static_cast<float>(1e-6);
constexpr float INSIDE_LO = static_cast<float>(-1e-6);
constexpr float INSIDE_HI = static_cast<float>(1.001);
constexpr float OVERLAP_EPS = static_cast<float>(1e-3);
constexpr float SPLIT_GAP = static_cast<float>(1e-9);
constexpr float SPLIT_MIN = static_cast<float>(1e-6);

__device__ __forceinline__ bool better(float d, int i, float bd, int bi) {
    return d < bd || (d == bd && i < bi);
}

__global__ void __launch_bounds__(THREADS)
ems_project_kernel(const float* __restrict__ cents, const float* __restrict__ dims,
                   float* __restrict__ out, uint8_t* __restrict__ placed,
                   int32_t* __restrict__ overflow, int N) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ float s_c[NMAX * 3], s_d[NMAX * 3];
    __shared__ float s_emin[EMAX * 3], s_emax[EMAX * 3];
    __shared__ float s_pmin[NMAX * 3], s_pmax[NMAX * 3];
    __shared__ uint8_t s_done[NMAX];
    __shared__ float s_wd[NWARPS];
    __shared__ int s_wi[NWARPS];
    __shared__ int s_E, s_P, s_state, s_left;

    const float* rc = cents + (size_t)row * N * 3;
    const float* rd = dims + (size_t)row * N * 3;
    float* ro = out + (size_t)row * N * 3;
    uint8_t* rp = placed + (size_t)row * N;

    for (int i = tid; i < N * 3; i += THREADS) {
        s_c[i] = rc[i];
        s_d[i] = rd[i];
    }
    for (int i = tid; i < N; i += THREADS) s_done[i] = 0;
    if (tid == 0) {
        s_E = 1;
        s_P = 0;
        s_state = 0;  // 0 running, 1 all placed, 2 gave up (items stay -1), 3 overflow
        s_left = N;
        for (int a = 0; a < 3; ++a) {
            s_emin[a] = 0.f;
            s_emax[a] = 1.f;
        }
    }
    __syncthreads();

    for (int step = 0; step < N; ++step) {
        const int E = s_E;
        const int P = s_P;
        const int per_item = E * 8;
        const int total = N * per_item;

        float bd = INFINITY;
        int bi = INT_MAX;
        for (int idx = tid; idx < total; idx += THREADS) {
            const int item = idx / per_item;
            if (s_done[item]) continue;
            const int rem = idx - item * per_item;
            const int e = rem >> 3;
            const int k = rem & 7;

            const float* dm = &s_d[item * 3];
            const float* em = &s_emin[e * 3];
            const float* ex = &s_emax[e * 3];

            // fit: (emax - emin) + 1e-6 >= dim on all axes
            bool ok = true;
#pragma unroll
            for (int a = 0; a < 3; ++a) ok = ok && (((ex[a] - em[a]) + FIT_TOL) >= dm[a]);
            if (!ok) continue;

            float mn[3], mx[3], ct[3];
#pragma unroll
            for (int a = 0; a < 3; ++a) {
                const bool high = (k >> (2 - a)) & 1;
                mn[a] = high ? (ex[a] - dm[a]) : em[a];
                mx[a] = mn[a] + dm[a];
                ct[a] = (mn[a] + mx[a]) / 2.0f;
            }
#pragma unroll
            for (int a = 0; a < 3; ++a) ok = ok && (mn[a] >= INSIDE_LO) && (mx[a] <= INSIDE_HI);
            if (!ok) continue;

            for (int p = 0; p < P && ok; ++p) {
                const float* pm = &s_pmin[p * 3];
                const float* px = &s_pmax[p * 3];
                const bool ov = (mn[0] < (px[0] - OVERLAP_EPS)) && (mx[0] > (pm[0] + OVERLAP_EPS)) &&
                                (mn[1] < (px[1] - OVERLAP_EPS)) && (mx[1] > (pm[1] + OVERLAP_EPS)) &&
                                (mn[2] < (px[2] - OVERLAP_EPS)) && (mx[2] > (pm[2] + OVERLAP_EPS));
                if (ov) ok = false;
            }
            if (!ok) continue;

            const float* c = &s_c[item * 3];
            const float x = c[0] - ct[0], y = c[1] - ct[1], z = c[2] - ct[2];
            float acc = __fmaf_rn(x, x, 0.f);
            acc = __fmaf_rn(y, y, acc);
            acc = __fmaf_rn(z, z, acc);
            const float d = sqrtf(acc);
            if (better(d, idx, bd, bi)) {
                bd = d;
                bi = idx;
            }
        }

#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float od = __shfl_down_sync(0xffffffffu, bd, off);
            const int oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (better(od, oi, bd, bi)) {
                bd = od;
                bi = oi;
            }
        }
        if (lane == 0) {
            s_wd[warp] = bd;
            s_wi[warp] = bi;
        }
        __syncthreads();

        if (tid == 0) {
            float fd = s_wd[0];
            int fi = s_wi[0];
            for (int w = 1; w < NWARPS; ++w)
                if (better(s_wd[w], s_wi[w], fd, fi)) {
                    fd = s_wd[w];
                    fi = s_wi[w];
                }

            if (fi == INT_MAX) {  // nothing feasible: remaining items are unplaceable
                for (int i = 0; i < N; ++i)
                    if (!s_done[i]) ro[i * 3] = ro[i * 3 + 1] = ro[i * 3 + 2] = -1.f;
                s_state = 2;
            } else {
                const int item = fi / per_item;
                const int rem = fi - item * per_item;
                const int e = rem >> 3;
                const int k = rem & 7;

                float pmn[3], pmx[3], emn[3], emx[3];
                for (int a = 0; a < 3; ++a) {
                    emn[a] = s_emin[e * 3 + a];
                    emx[a] = s_emax[e * 3 + a];
                    const float dm = s_d[item * 3 + a];
                    const bool high = (k >> (2 - a)) & 1;
                    pmn[a] = high ? (emx[a] - dm) : emn[a];
                    pmx[a] = pmn[a] + dm;
                    ro[item * 3 + a] = (pmn[a] + pmx[a]) / 2.0f;
                    s_pmin[P * 3 + a] = pmn[a];
                    s_pmax[P * 3 + a] = pmx[a];
                }
                rp[item] = 1;
                s_done[item] = 1;
                s_P = P + 1;

                // delete slot e (keep creation order), then append up to 6 children
                for (int j = e; j < E - 1; ++j)
                    for (int a = 0; a < 3; ++a) {
                        s_emin[j * 3 + a] = s_emin[(j + 1) * 3 + a];
                        s_emax[j * 3 + a] = s_emax[(j + 1) * 3 + a];
                    }
                int newE = E - 1;
                bool over = false;
                for (int axis = 0; axis < 3; ++axis) {
                    for (int side = 0; side < 2; ++side) {
                        float nmn[3] = {emn[0], emn[1], emn[2]};
                        float nmx[3] = {emx[0], emx[1], emx[2]};
                        if (side == 0) {  // below
                            if (!(pmn[axis] > (emn[axis] + SPLIT_GAP))) continue;
                            nmx[axis] = pmn[axis];
                        } else {  // above
                            if (!(pmx[axis] < (emx[axis] - SPLIT_GAP))) continue;
                            nmn[axis] = pmx[axis];
                        }
                        if ((nmx[0] - nmn[0]) > SPLIT_MIN && (nmx[1] - nmn[1]) > SPLIT_MIN &&
                            (nmx[2] - nmn[2]) > SPLIT_MIN) {
                            if (newE >= EMAX) {
                                over = true;
                            } else {
                                for (int a = 0; a < 3; ++a) {
                                    s_emin[newE * 3 + a] = nmn[a];
                                    s_emax[newE * 3 + a] = nmx[a];
                                }
                                ++newE;
                            }
                        }
                    }
                }
                s_E = newE;
                s_left -= 1;
                if (over) {
                    overflow[row] = 1;
                    s_state = 3;
                } else if (s_left == 0) {
                    s_state = 1;
                }
            }
        }
        __syncthreads();
        if (s_state != 0) break;
    }
}

}  // namespace

std::vector<torch::Tensor> ems_project_cuda(torch::Tensor cents, torch::Tensor dims) {
    TORCH_CHECK(cents.is_cuda() && dims.is_cuda(), "ems_project: CUDA tensors required");
    TORCH_CHECK(cents.scalar_type() == torch::kFloat32 && dims.scalar_type() == torch::kFloat32,
                "ems_project: float32 required");
    TORCH_CHECK(cents.dim() == 3 && cents.sizes() == dims.sizes() && cents.size(2) == 3,
                "ems_project: expected (R, N, 3) for both inputs");
    const int64_t R = cents.size(0);
    const int N = static_cast<int>(cents.size(1));
    TORCH_CHECK(N <= NMAX, "ems_project: N must be <= ", NMAX);
    cents = cents.contiguous();
    dims = dims.contiguous();
    auto out = torch::zeros_like(cents);
    auto placed = torch::zeros({R, N}, cents.options().dtype(torch::kBool));
    auto overflow = torch::zeros({R}, cents.options().dtype(torch::kInt32));
    if (R == 0) return {out, placed, overflow};
    auto stream = c10::cuda::getCurrentCUDAStream();
    ems_project_kernel<<<static_cast<unsigned>(R), THREADS, 0, stream.stream()>>>(
        cents.data_ptr<float>(), dims.data_ptr<float>(), out.data_ptr<float>(),
        reinterpret_cast<uint8_t*>(placed.data_ptr<bool>()), overflow.data_ptr<int32_t>(), N);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, placed, overflow};
}
