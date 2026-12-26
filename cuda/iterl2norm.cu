// IterL2Norm as a fused CUDA kernel: the whole LayerNorm stays on-chip.
//
// Each GPU block normalizes one vector:
//   1. read the vector from VRAM ONCE, into registers (on-chip)
//   2. mean shift            (block-wide sum)
//   3. m = sum of squares    (block-wide sum)
//   4. exponent guess + corrections (Eq. 6, 10, 5), only multiply and add
//   5. write the result to VRAM ONCE
// No square root and no division run on the GPU: sqrt(d) and 1/d are
// computed once on the CPU and passed in, like the paper's pre-stored constants.
//
// Build and run (GTX 1070 Ti / 1080 are compute capability 6.1):
//   nvcc -O3 -arch=sm_61 -o iterl2norm iterl2norm.cu
//   ./iterl2norm                  (5 iterations, all Table I lengths)
//   ./iterl2norm 10               (10 iterations)
//   ./iterl2norm 5 1024 768 768   (5 iterations, only these lengths, in this order)

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include <cuda_runtime.h>

#define CHECK(call)                                                            \
    do {                                                                       \
        cudaError_t err_ = (call);                                             \
        if (err_ != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error: %s (%s:%d)\n",                       \
                    cudaGetErrorString(err_), __FILE__, __LINE__);             \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

constexpr int THREADS = 256;          // threads per block (8 warps)
constexpr int MAX_PER_THREAD = 48;    // 256 x 48 = 12,288, the largest OPT length
constexpr float LAM_COEF = 0.4f;      // same constant as iterl2norm.py

// ---------------------------------------------------------------------------
// Sum one value per thread across the whole block.
// Step 1: each warp of 32 threads adds its values with shuffles (registers only).
// Step 2: the 8 warp totals go into shared memory, and warp 0 adds those.
// ---------------------------------------------------------------------------
__device__ float block_sum(float v, float* scratch) {
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_down_sync(0xffffffff, v, offset);

    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;
    if (lane == 0) scratch[warp] = v;
    __syncthreads();

    v = (threadIdx.x < THREADS / 32) ? scratch[lane] : 0.0f;
    if (warp == 0)
        for (int offset = 16; offset > 0; offset >>= 1)
            v += __shfl_down_sync(0xffffffff, v, offset);
    if (threadIdx.x == 0) scratch[0] = v;
    __syncthreads();

    float total = scratch[0];
    __syncthreads();                  // scratch can be reused after this
    return total;
}

// ---------------------------------------------------------------------------
// The fused kernel: one block per vector, everything between the read and the
// write happens in registers and shared memory.
// PER is how many elements each thread holds. It's a template parameter so the
// compiler builds one version per size: a short vector then uses few registers,
// more blocks fit on each SM, and the GPU stays busy.
// ---------------------------------------------------------------------------
template <int PER>
__global__ void iterl2norm_fused(const float* __restrict__ x, float* __restrict__ out,
                                 const float* __restrict__ gamma, const float* __restrict__ beta,
                                 int d, float inv_d, float sqrt_d, int n_iters) {
    __shared__ float scratch[32];
    __shared__ float scale;           // sqrt(d) * a, shared by the whole block

    const float* row = x + (size_t)blockIdx.x * d;
    float* out_row = out + (size_t)blockIdx.x * d;

    // 1. Read the vector once. Thread t holds elements t, t+256, t+512, ...
    float v[PER];
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < PER; k++) {
        int i = threadIdx.x + k * THREADS;
        v[k] = (i < d) ? row[i] : 0.0f;
        s += v[k];
    }

    // 2. Mean shift: y = x - mean   (multiply by the pre-computed 1/d, no divide)
    float mean = block_sum(s, scratch) * inv_d;
    float sq = 0.0f;
#pragma unroll
    for (int k = 0; k < PER; k++) {
        int i = threadIdx.x + k * THREADS;
        if (i < d) {
            v[k] -= mean;
            sq += v[k] * v[k];
        }
    }

    // 3. m = ||y||^2
    float m = block_sum(sq, scratch);

    // 4. One thread finds a = 1/sqrt(m): exponent guess, then corrections
    if (threadIdx.x == 0) {
        int e;
        frexpf(m, &e);                                  // m = mantissa * 2^e, mantissa in [0.5, 1)
        float a = exp2f(-0.5f * e);                     // Eq. (6)
        float lam = LAM_COEF * exp2f(-(float)(e - 1));  // Eq. (10)
        for (int t = 0; t < n_iters; t++)
            a = a + lam * m * a * (1.0f - m * a * a);   // Eq. (5)
        scale = sqrt_d * a;
    }
    __syncthreads();

    // 5. Write the result once: z = gamma * (sqrt(d) * a * y) + beta
#pragma unroll
    for (int k = 0; k < PER; k++) {
        int i = threadIdx.x + k * THREADS;
        if (i < d) out_row[i] = gamma[i] * (scale * v[k]) + beta[i];
    }
}

// Pick the smallest kernel version that fits d (256 threads x PER elements)
void launch(int n_rows, const float* x, float* out, const float* gamma, const float* beta,
            int d, float inv_d, float sqrt_d, int n_iters) {
    int per = (d + THREADS - 1) / THREADS;
#define RUN(P) iterl2norm_fused<P><<<n_rows, THREADS>>>(x, out, gamma, beta, d, inv_d, sqrt_d, n_iters)
    if (per <= 3) RUN(3);
    else if (per <= 4) RUN(4);
    else if (per <= 8) RUN(8);
    else if (per <= 10) RUN(10);
    else if (per <= 16) RUN(16);
    else if (per <= 20) RUN(20);
    else if (per <= 28) RUN(28);
    else if (per <= 36) RUN(36);
    else if (per <= MAX_PER_THREAD) RUN(48);
    else { fprintf(stderr, "d = %d is too long (max %d)\n", d, THREADS * MAX_PER_THREAD); exit(1); }
#undef RUN
}

// ---------------------------------------------------------------------------
// CPU references
// ---------------------------------------------------------------------------
// Exact LayerNorm in double precision, no epsilon (the "true" answer)
void layernorm_exact(const float* x, double* out, int d) {
    double mean = 0.0;
    for (int i = 0; i < d; i++) mean += x[i];
    mean /= d;
    double var = 0.0;
    for (int i = 0; i < d; i++) var += (x[i] - mean) * (x[i] - mean);
    double inv_std = 1.0 / std::sqrt(var / d);
    for (int i = 0; i < d; i++) out[i] = (x[i] - mean) * inv_std;
}

// The same IterL2Norm math in FP32 on the CPU, to check the kernel
void iterl2norm_cpu(const float* x, float* out, int d, int n_iters) {
    float mean = 0.0f;
    for (int i = 0; i < d; i++) mean += x[i];
    mean *= 1.0f / d;
    std::vector<float> y(d);
    float m = 0.0f;
    for (int i = 0; i < d; i++) {
        y[i] = x[i] - mean;
        m += y[i] * y[i];
    }
    int e;
    std::frexp(m, &e);
    float a = std::exp2(-0.5f * e);
    float lam = LAM_COEF * std::exp2(-(float)(e - 1));
    for (int t = 0; t < n_iters; t++) a = a + lam * m * a * (1.0f - m * a * a);
    float scale = std::sqrt((float)d) * a;
    for (int i = 0; i < d; i++) out[i] = scale * y[i];
}

int main(int argc, char** argv) {
    int n_iters = (argc > 1) ? atoi(argv[1]) : 5;
    const int N = 4096;                                // vectors per length
    const int REPEATS = 100;                           // timed launches per length
    std::vector<int> lengths = {768, 1024, 2048, 2560, 4096, 5120, 7168, 9216, 12288};
    if (argc > 2) {                                    // lengths given on the command line
        lengths.clear();
        for (int i = 2; i < argc; i++) lengths.push_back(atoi(argv[i]));
    }

    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s (compute %d.%d), %d iterations, %d vectors per length\n\n",
           prop.name, prop.major, prop.minor, n_iters, N);
    printf("%6s | %12s %12s | %10s %10s\n", "d", "err vs exact", "GPU vs CPU", "time (us)", "GB/s");

    std::mt19937 rng(0);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);

    // Warm up: an idle GPU starts at low clock speeds, so run the kernel
    // nonstop for about half a second before timing anything.
    {
        const int d = 4096;
        float *wx, *wo, *wg, *wb;
        CHECK(cudaMalloc(&wx, (size_t)N * d * sizeof(float)));
        CHECK(cudaMalloc(&wo, (size_t)N * d * sizeof(float)));
        CHECK(cudaMalloc(&wg, d * sizeof(float)));
        CHECK(cudaMalloc(&wb, d * sizeof(float)));
        CHECK(cudaMemset(wx, 0, (size_t)N * d * sizeof(float)));
        CHECK(cudaMemset(wg, 0, d * sizeof(float)));
        CHECK(cudaMemset(wb, 0, d * sizeof(float)));
        cudaEvent_t t0, t1;
        CHECK(cudaEventCreate(&t0));
        CHECK(cudaEventCreate(&t1));
        CHECK(cudaEventRecord(t0));
        float elapsed = 0.0f;
        while (elapsed < 500.0f) {
            for (int i = 0; i < 20; i++)
                launch(N, wx, wo, wg, wb, d, 1.0f / d, 64.0f, n_iters);
            CHECK(cudaEventRecord(t1));
            CHECK(cudaEventSynchronize(t1));
            CHECK(cudaEventElapsedTime(&elapsed, t0, t1));
        }
        CHECK(cudaEventDestroy(t0));
        CHECK(cudaEventDestroy(t1));
        CHECK(cudaFree(wx));
        CHECK(cudaFree(wo));
        CHECK(cudaFree(wg));
        CHECK(cudaFree(wb));
    }

    for (int d : lengths) {
        size_t count = (size_t)N * d;
        std::vector<float> h_x(count), h_out(count), h_gamma(d, 1.0f), h_beta(d, 0.0f);
        for (auto& val : h_x) val = uniform(rng);

        float *d_x, *d_out, *d_gamma, *d_beta;
        CHECK(cudaMalloc(&d_x, count * sizeof(float)));
        CHECK(cudaMalloc(&d_out, count * sizeof(float)));
        CHECK(cudaMalloc(&d_gamma, d * sizeof(float)));
        CHECK(cudaMalloc(&d_beta, d * sizeof(float)));
        CHECK(cudaMemcpy(d_x, h_x.data(), count * sizeof(float), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_gamma, h_gamma.data(), d * sizeof(float), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_beta, h_beta.data(), d * sizeof(float), cudaMemcpyHostToDevice));

        float inv_d = 1.0f / d, sqrt_d = std::sqrt((float)d);

        // Run once and check correctness
        launch(N, d_x, d_out, d_gamma, d_beta, d, inv_d, sqrt_d, n_iters);
        CHECK(cudaGetLastError());
        CHECK(cudaMemcpy(h_out.data(), d_out, count * sizeof(float), cudaMemcpyDeviceToHost));

        std::vector<double> exact(d);
        std::vector<float> cpu(d);
        double err_exact = 0.0, err_cpu = 0.0;
        for (int r = 0; r < N; r++) {
            const float* xr = h_x.data() + (size_t)r * d;
            const float* gr = h_out.data() + (size_t)r * d;
            layernorm_exact(xr, exact.data(), d);
            iterl2norm_cpu(xr, cpu.data(), d, n_iters);
            for (int i = 0; i < d; i++) {
                err_exact += std::fabs(gr[i] - exact[i]);
                err_cpu = std::fmax(err_cpu, std::fabs(gr[i] - cpu[i]));
            }
        }
        err_exact /= count;

        // Time it
        cudaEvent_t start, stop;
        CHECK(cudaEventCreate(&start));
        CHECK(cudaEventCreate(&stop));
        for (int w = 0; w < 10; w++)
            launch(N, d_x, d_out, d_gamma, d_beta, d, inv_d, sqrt_d, n_iters);
        CHECK(cudaEventRecord(start));
        for (int rep = 0; rep < REPEATS; rep++)
            launch(N, d_x, d_out, d_gamma, d_beta, d, inv_d, sqrt_d, n_iters);
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));
        float ms;
        CHECK(cudaEventElapsedTime(&ms, start, stop));
        float us = 1000.0f * ms / REPEATS;
        double gbps = 2.0 * count * sizeof(float) / (us * 1e3);   // one read + one write

        printf("%6d | %12.2e %12.2e | %10.1f %10.1f\n", d, err_exact, err_cpu, us, gbps);

        CHECK(cudaEventDestroy(start));
        CHECK(cudaEventDestroy(stop));
        CHECK(cudaFree(d_x));
        CHECK(cudaFree(d_out));
        CHECK(cudaFree(d_gamma));
        CHECK(cudaFree(d_beta));
    }
    return 0;
}
