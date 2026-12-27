// Free phase of the constraint-aware projection (Algorithm 1) on the GPU, float64.
//
// ca_projection.ca_project_single places the constrained cuboids first (this calls the user rule `f`, so it
// stays on the CPU) and then only runs `best_free` steps: greedy P_C over the remaining cuboids.  This kernel
// continues from the CPU's state (placed boxes + free-space list in order) and runs that loop for every
// candidate at once, one thread block per candidate.
//
// Equal to the numpy code (float64, same operation order; compile with --fmad=false):
//   candidate  p = corner + D/2,  box = [p - D/2, p + D/2]            (re-derived from p, like the numpy code)
//   fit        (emax - emin) + 1e-6 >= D          inside  min >= -1e-6 and max <= 1.001
//   overlap    min < pmax - 1e-3 and max > pmin + 1e-3 against every placed box (pmin/pmax = fixed -+ D/2)
//   distance   sqrt((x0*x0 + x1*x1) + x2*x2)      (numpy: sqrt(add.reduce(x*x, axis=1)); NO fma)
//   tie-break  strictly-better only, scanning item asc, free-space list order, corner 0..7  == lowest flat index
//   split      commit() with e_idx: delete the chosen free space, append its children (below/above per axis)
// Rows whose free-space list would exceed EMAX are flagged in `overflow` and redone on the CPU.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

#include <climits>
#include <cstdint>

namespace {

constexpr int NMAX = 64;
constexpr int EMAX = 256;
constexpr int THREADS = 128;
constexpr int NWARPS = THREADS / 32;

constexpr double FIT_TOL = 1e-6;
constexpr double EPS = 1e-3;
constexpr double INSIDE_HI = 1.001;
constexpr double SPLIT_GAP = 1e-9;
constexpr double SPLIT_MIN = 1e-6;

__device__ __forceinline__ bool better(double d, int i, double bd, int bi) {
    return d < bd || (d == bd && i < bi);
}

__global__ void __launch_bounds__(THREADS)
ca_free_kernel(const double* __restrict__ cents, const double* __restrict__ dims,
               double* __restrict__ fixed, uint8_t* __restrict__ placed,
               const double* __restrict__ ems_min_in, const double* __restrict__ ems_max_in,
               const int32_t* __restrict__ ems_n_in, int32_t* __restrict__ overflow, int N, int E_in) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ double s_c[NMAX * 3], s_d[NMAX * 3];
    __shared__ double s_emin[EMAX * 3], s_emax[EMAX * 3];
    __shared__ double s_pmin[NMAX * 3], s_pmax[NMAX * 3];
    __shared__ int s_pitem[NMAX];  // item behind each placed box (for bookkeeping only)
    __shared__ uint8_t s_done[NMAX];
    __shared__ double s_wd[NWARPS];
    __shared__ int s_wi[NWARPS];
    __shared__ int s_E, s_P, s_state;

    const double* rc = cents + (size_t)row * N * 3;
    const double* rd = dims + (size_t)row * N * 3;
    double* rf = fixed + (size_t)row * N * 3;
    uint8_t* rp = placed + (size_t)row * N;

    for (int i = tid; i < N * 3; i += THREADS) {
        s_c[i] = rc[i];
        s_d[i] = rd[i];
    }
    const int E0 = ems_n_in[row];
    for (int i = tid; i < E0 * 3; i += THREADS) {
        s_emin[i] = ems_min_in[(size_t)row * E_in * 3 + i];
        s_emax[i] = ems_max_in[(size_t)row * E_in * 3 + i];
    }
    if (tid == 0) {
        // already-placed boxes: [fixed - D/2, fixed + D/2] exactly as the numpy code derives them
        int P = 0;
        for (int i = 0; i < N; ++i) {
            s_done[i] = rp[i];
            if (rp[i]) {
                for (int a = 0; a < 3; ++a) {
                    const double h = s_d[i * 3 + a] / 2.0;
                    s_pmin[P * 3 + a] = rf[i * 3 + a] - h;
                    s_pmax[P * 3 + a] = rf[i * 3 + a] + h;
                }
                s_pitem[P] = i;
                ++P;
            }
        }
        s_P = P;
        s_E = E0;
        s_state = 0;
    }
    __syncthreads();

    for (int step = 0; step < N; ++step) {
        const int E = s_E;
        const int P = s_P;
        const int per_item = E * 8;
        const int total = N * per_item;

        double bd = INFINITY;
        int bi = INT_MAX;
        for (int idx = tid; idx < total; idx += THREADS) {
            const int item = idx / per_item;
            if (s_done[item]) continue;
            const int rem = idx - item * per_item;
            const int e = rem >> 3;
            const int k = rem & 7;

            const double* dm = &s_d[item * 3];
            const double* em = &s_emin[e * 3];
            const double* ex = &s_emax[e * 3];

            bool ok = true;
#pragma unroll
            for (int a = 0; a < 3; ++a) ok = ok && (((ex[a] - em[a]) + FIT_TOL) >= dm[a]);
            if (!ok) continue;

            double p[3], mn[3], mx[3];
#pragma unroll
            for (int a = 0; a < 3; ++a) {
                const bool high = (k >> (2 - a)) & 1;
                const double h = dm[a] / 2.0;
                const double corner = high ? (ex[a] - dm[a]) : em[a];
                p[a] = corner + h;
                mn[a] = p[a] - h;
                mx[a] = p[a] + h;
            }
#pragma unroll
            for (int a = 0; a < 3; ++a) ok = ok && (mn[a] >= -FIT_TOL) && (mx[a] <= INSIDE_HI);
            if (!ok) continue;

            for (int q = 0; q < P && ok; ++q) {
                const double* pm = &s_pmin[q * 3];
                const double* px = &s_pmax[q * 3];
                const bool ov = (mn[0] < (px[0] - EPS)) && (mx[0] > (pm[0] + EPS)) &&
                                (mn[1] < (px[1] - EPS)) && (mx[1] > (pm[1] + EPS)) &&
                                (mn[2] < (px[2] - EPS)) && (mx[2] > (pm[2] + EPS));
                if (ov) ok = false;
            }
            if (!ok) continue;

            const double* c = &s_c[item * 3];
            const double x = p[0] - c[0], y = p[1] - c[1], z = p[2] - c[2];
            const double d = sqrt((x * x + y * y) + z * z);  // --fmad=false: no contraction
            if (better(d, idx, bd, bi)) {
                bd = d;
                bi = idx;
            }
        }

#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const double od = __shfl_down_sync(0xffffffffu, bd, off);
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
            double fd = s_wd[0];
            int fi = s_wi[0];
            for (int w = 1; w < NWARPS; ++w)
                if (better(s_wd[w], s_wi[w], fd, fi)) {
                    fd = s_wd[w];
                    fi = s_wi[w];
                }

            if (fi == INT_MAX) {  // best_free found nothing: remaining items stay unplaced
                s_state = 2;
            } else {
                const int item = fi / per_item;
                const int rem = fi - item * per_item;
                const int e = rem >> 3;
                const int k = rem & 7;

                double pc[3], bmn[3], bmx[3], emn[3], emx[3];
                for (int a = 0; a < 3; ++a) {
                    emn[a] = s_emin[e * 3 + a];
                    emx[a] = s_emax[e * 3 + a];
                    const double dm = s_d[item * 3 + a];
                    const double h = dm / 2.0;
                    const bool high = (k >> (2 - a)) & 1;
                    pc[a] = (high ? (emx[a] - dm) : emn[a]) + h;
                    bmn[a] = pc[a] - h;
                    bmx[a] = pc[a] + h;
                    rf[item * 3 + a] = pc[a];
                    s_pmin[P * 3 + a] = bmn[a];
                    s_pmax[P * 3 + a] = bmx[a];
                }
                rp[item] = 1;
                s_done[item] = 1;
                s_pitem[P] = item;
                s_P = P + 1;

                for (int j = e; j < E - 1; ++j)
                    for (int a = 0; a < 3; ++a) {
                        s_emin[j * 3 + a] = s_emin[(j + 1) * 3 + a];
                        s_emax[j * 3 + a] = s_emax[(j + 1) * 3 + a];
                    }
                int newE = E - 1;
                bool over = false;
                for (int axis = 0; axis < 3; ++axis) {
                    for (int side = 0; side < 2; ++side) {
                        double nmn[3] = {emn[0], emn[1], emn[2]};
                        double nmx[3] = {emx[0], emx[1], emx[2]};
                        if (side == 0) {  // below
                            if (!(bmn[axis] > (emn[axis] + SPLIT_GAP))) continue;
                            nmx[axis] = bmn[axis];
                        } else {  // above
                            if (!(bmx[axis] < (emx[axis] - SPLIT_GAP))) continue;
                            nmn[axis] = bmx[axis];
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
                if (over) {
                    overflow[row] = 1;
                    s_state = 3;
                }
            }
        }
        __syncthreads();
        if (s_state != 0) break;
    }
}

}  // namespace

std::vector<torch::Tensor> ca_free_cuda(torch::Tensor cents, torch::Tensor dims, torch::Tensor fixed,
                                        torch::Tensor placed, torch::Tensor ems_min, torch::Tensor ems_max,
                                        torch::Tensor ems_n) {
    TORCH_CHECK(cents.is_cuda(), "ca_free: CUDA tensors required");
    TORCH_CHECK(cents.scalar_type() == torch::kFloat64 && dims.scalar_type() == torch::kFloat64 &&
                    fixed.scalar_type() == torch::kFloat64 && ems_min.scalar_type() == torch::kFloat64 &&
                    ems_max.scalar_type() == torch::kFloat64,
                "ca_free: float64 required");
    TORCH_CHECK(placed.scalar_type() == torch::kBool && ems_n.scalar_type() == torch::kInt32, "ca_free: bad dtypes");
    const int64_t R = cents.size(0);
    const int N = static_cast<int>(cents.size(1));
    const int E_in = static_cast<int>(ems_min.size(1));
    TORCH_CHECK(N <= NMAX, "ca_free: N must be <= ", NMAX);
    TORCH_CHECK(E_in <= EMAX, "ca_free: free-space list longer than ", EMAX, " (filter such rows out first)");
    auto cc = cents.contiguous(), dd = dims.contiguous();
    auto fx = fixed.clone().contiguous();
    auto pl = placed.clone().contiguous();
    auto emn = ems_min.contiguous(), emx = ems_max.contiguous(), en = ems_n.contiguous();
    auto overflow = torch::zeros({R}, cents.options().dtype(torch::kInt32));
    if (R == 0) return {fx, pl, overflow};
    auto stream = c10::cuda::getCurrentCUDAStream();
    ca_free_kernel<<<static_cast<unsigned>(R), THREADS, 0, stream.stream()>>>(
        cc.data_ptr<double>(), dd.data_ptr<double>(), fx.data_ptr<double>(),
        reinterpret_cast<uint8_t*>(pl.data_ptr<bool>()), emn.data_ptr<double>(), emx.data_ptr<double>(),
        en.data_ptr<int32_t>(), overflow.data_ptr<int32_t>(), N, E_in);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {fx, pl, overflow};
}
