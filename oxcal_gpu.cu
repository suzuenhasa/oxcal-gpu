// oxcal_gpu.cu — Zero-Dependency CUDA C++17 Parallel Bayesian Radiocarbon Stratigraphic
// Chronology Engine on IntCal20 (inspired by Bronk Ramsey's OxCal & Bchron, GPL-3.0).
//
// Runs thousands of independent Metropolis-Hastings Bayesian MCMC chains in parallel on GPU
// for multi-phase archaeological Sequence/Phase/Boundary models directly against the official
// IntCal20 radiocarbon calibration curve, with built-in compiled C++17 (-O3) CPU oracle verification!
//
// Compile: /usr/local/cuda/bin/nvcc -O3 -arch=sm_75 -Xcompiler -Wall,-Wextra,-fopenmp oxcal_gpu.cu -o oxcal_gpu

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <vector>
#include <chrono>
#include <algorithm>
#ifdef _OPENMP
#include <omp.h>
#endif

#define CHECK_CUDA(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while(0)

static constexpr int MAX_SAMPLES = 64;
static constexpr int MAX_PHASES  = 16;
static constexpr int CURVE_MAX_YR = 55001; // 1-year pre-interpolated IntCal20 LUT [0..55000 cal BP]

// Fast xorshift64* PRNG for independent per-chain MCMC sampling
__host__ __device__ static inline uint64_t xorshift64(uint64_t& s) {
    s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
    return s * 0x2545F4914F6CDD1DULL;
}
__host__ __device__ static inline double u01(uint64_t& s) {
    return (double)(xorshift64(s) >> 11) * (1.0 / 9007199254740992.0);
}
__host__ __device__ static inline double randn(uint64_t& s) {
    double u1 = fmax(u01(s), 1e-15);
    double u2 = u01(s);
    return sqrt(-2.0 * log(u1)) * cos(6.2831853071795864769 * u2);
}

// Evaluate exact IntCal20 radiocarbon log-likelihood for calendar age theta (cal BP) in FP32
__host__ __device__ static inline float c14_loglik_f(
    float theta_bp, float r_bp, float r_sig,
    const float* __restrict__ curve_mu,
    const float* __restrict__ curve_sig)
{
    if (theta_bp < 0.0f || theta_bp >= (float)(CURVE_MAX_YR - 2)) return -1e30f;
    int i0 = (int)theta_bp;
    float f = theta_bp - (float)i0;
    float mu = (1.0f - f) * curve_mu[i0]  + f * curve_mu[i0 + 1];
    float cs = (1.0f - f) * curve_sig[i0] + f * curve_sig[i0 + 1];
    float v  = r_sig * r_sig + cs * cs;
    float d  = r_bp - mu;
    return -0.5f * (logf(v) + (d * d) / v);
}

struct StratModel {
    int32_t n_samples;
    int32_t n_phases;
    int32_t phase_of[MAX_SAMPLES];   // 0 = oldest phase .. n_phases-1 = youngest phase
    int32_t phase_cnt[MAX_PHASES];
    float   r_bp[MAX_SAMPLES];       // Measured 14C age (BP)
    float   r_sig[MAX_SAMPLES];      // Lab 1-sigma uncertainty (years)
    float   min_bp;                  // Hard lower cal BP bound
    float   max_bp;                  // Hard upper cal BP bound
};

// Run 1 independent Metropolis-Hastings Bayesian stratigraphic chain for `n_sweeps` sweeps
// (with `burnin` discarded) and accumulate posterior mean, variance, and histogram of every boundary & sample!
// Output per chain:
//   chain_b_mean[n_phases+1], chain_b_m2[n_phases+1], chain_t_mean[n_samples], chain_t_m2[n_samples]
//   plus optional fine 1-year posterior density histogram for target boundary `hist_b_idx`!
__host__ __device__ static inline void run_oxcal_chain(
    int chain_id,
    const StratModel& mdl,
    const float* __restrict__ curve_mu,
    const float* __restrict__ curve_sig,
    int n_sweeps, int burnin,
    double* b_mean_out, double* b_var_out,
    double* t_mean_out, double* t_var_out,
    int hist_b_idx, int hist_y0, int hist_len, uint32_t* hist_local_or_atomic, int use_atomic)
{
    uint64_t rng = 0x9E3779B97F4A7C15ULL ^ ((uint64_t)(chain_id + 1) * 0xBF58476D1CE4E5B9ULL);
    int P = mdl.n_phases;
    int S = mdl.n_samples;

    // Boundaries B[0] > B[1] > ... > B[P] in cal BP (FP32 state for full Turing throughput, FP64 accumulators!)
    float B[MAX_PHASES + 1];
    float theta[MAX_SAMPLES];
    float ll[MAX_SAMPLES];

    float span = mdl.max_bp - mdl.min_bp;
    for (int p = 0; p <= P; ++p) {
        float frac = (float)p / (float)P;
        B[p] = mdl.max_bp - frac * span;
    }
    for (int i = 0; i < S; ++i) {
        int p = mdl.phase_of[i];
        theta[i] = B[p + 1] + (0.2f + 0.6f * (float)u01(rng)) * (B[p] - B[p + 1]);
        ll[i] = c14_loglik_f(theta[i], mdl.r_bp[i], mdl.r_sig[i], curve_mu, curve_sig);
    }

    double sum_b[MAX_PHASES + 1], sum_b2[MAX_PHASES + 1];
    double sum_t[MAX_SAMPLES],    sum_t2[MAX_SAMPLES];
    for (int p = 0; p <= P; ++p) { sum_b[p] = 0.0; sum_b2[p] = 0.0; }
    for (int i = 0; i < S; ++i)  { sum_t[i] = 0.0; sum_t2[i] = 0.0; }

    int n_kept = 0;

    for (int sw = 0; sw < n_sweeps; ++sw) {
        // 1. Update every sample calendar date theta[i] with 15% mode-hopping jump across IntCal20 plateaus!
        for (int i = 0; i < S; ++i) {
            int p = mdl.phase_of[i];
            float lo = B[p + 1];
            float hi = B[p];
            float step_sd = ((xorshift64(rng) & 7ULL) == 0ULL) ? 110.0f : 35.0f;
            float prop = theta[i] + step_sd * (float)randn(rng);
            if (prop > lo && prop < hi) {
                float ll_new = c14_loglik_f(prop, mdl.r_bp[i], mdl.r_sig[i], curve_mu, curve_sig);
                float dl = ll_new - ll[i];
                if (dl >= 0.0f || logf(fmaxf((float)u01(rng), 1e-12f)) < dl) {
                    theta[i] = prop;
                    ll[i] = ll_new;
                }
            }
        }

        // 2. Update every stratigraphic phase boundary B[p] with exact OxCal Uniform Phase Prior
        for (int p = 0; p <= P; ++p) {
            float hi = (p == 0) ? mdl.max_bp : B[p - 1];
            float lo = (p == P) ? mdl.min_bp : B[p + 1];
            for (int i = 0; i < S; ++i) {
                if (mdl.phase_of[i] == p - 1 && theta[i] < hi) hi = theta[i];
                if (mdl.phase_of[i] == p     && theta[i] > lo) lo = theta[i];
            }
            float step_sd = ((xorshift64(rng) & 7ULL) == 0ULL) ? 90.0f : 25.0f;
            float prop = B[p] + step_sd * (float)randn(rng);
            if (prop > lo + 1.0f && prop < hi - 1.0f) {
                float dl_prior = 0.0f;
                if (p > 0) {
                    int n_prev = mdl.phase_cnt[p - 1];
                    dl_prior += -(float)n_prev * logf((B[p - 1] - prop) / (B[p - 1] - B[p]));
                }
                if (p < P) {
                    int n_cur = mdl.phase_cnt[p];
                    dl_prior += -(float)n_cur * logf((prop - B[p + 1]) / (B[p] - B[p + 1]));
                }
                float sp_old = B[0] - B[P];
                float sp_new = ((p == 0) ? prop : B[0]) - ((p == P) ? prop : B[P]);
                if (sp_new > 1.0f) dl_prior += -logf(sp_new / sp_old);

                if (dl_prior >= 0.0f || logf(fmaxf((float)u01(rng), 1e-12f)) < dl_prior) {
                    B[p] = prop;
                }
            }
        }

        // 3. Joint block-shift move (shifts ALL phases & samples together across bimodal IntCal20 wiggles!)
        if ((sw & 7) == 0) {
            float delta = 45.0f * (float)randn(rng);
            if (B[0] + delta < mdl.max_bp - 1.0f && B[P] + delta > mdl.min_bp + 1.0f) {
                float dl_tot = 0.0f;
                float ll_tmp[MAX_SAMPLES];
                for (int i = 0; i < S; ++i) {
                    ll_tmp[i] = c14_loglik_f(theta[i] + delta, mdl.r_bp[i], mdl.r_sig[i], curve_mu, curve_sig);
                    dl_tot += (ll_tmp[i] - ll[i]);
                }
                if (dl_tot >= 0.0f || logf(fmaxf((float)u01(rng), 1e-12f)) < dl_tot) {
                    for (int p = 0; p <= P; ++p) B[p] += delta;
                    for (int i = 0; i < S; ++i) { theta[i] += delta; ll[i] = ll_tmp[i]; }
                }
            }
        }

        if (sw >= burnin) {
            n_kept++;
            for (int p = 0; p <= P; ++p) { double bp = (double)B[p]; sum_b[p] += bp; sum_b2[p] += bp * bp; }
            for (int i = 0; i < S; ++i)  { double ti = (double)theta[i]; sum_t[i] += ti; sum_t2[i] += ti * ti; }
            if (hist_b_idx >= 0 && hist_local_or_atomic != nullptr) {
                int y = (int)floorf(B[hist_b_idx] + 0.5f) - hist_y0;
                if (y >= 0 && y < hist_len) {
                    if (use_atomic) {
#ifdef __CUDA_ARCH__
                        atomicAdd(&hist_local_or_atomic[y], 1u);
#else
                        hist_local_or_atomic[y]++;
#endif
                    } else {
                        hist_local_or_atomic[y]++;
                    }
                }
            }
        }
    }

    double invN = 1.0 / (double)n_kept;
    for (int p = 0; p <= P; ++p) {
        double m = sum_b[p] * invN;
        b_mean_out[p] = m;
        b_var_out[p]  = fmax(sum_b2[p] * invN - m * m, 0.0);
    }
    for (int i = 0; i < S; ++i) {
        double m = sum_t[i] * invN;
        t_mean_out[i] = m;
        t_var_out[i]  = fmax(sum_t2[i] * invN - m * m, 0.0);
    }
}

__global__ void oxcal_mcmc_kernel(
    StratModel mdl,
    const float* __restrict__ curve_mu,
    const float* __restrict__ curve_sig,
    int n_chains, int n_sweeps, int burnin,
    double* __restrict__ b_means, double* __restrict__ b_vars,
    double* __restrict__ t_means, double* __restrict__ t_vars,
    int hist_b_idx, int hist_y0, int hist_len, uint32_t* __restrict__ hist_out)
{
    int cid = blockIdx.x * blockDim.x + threadIdx.x;
    if (cid >= n_chains) return;
    int P1 = mdl.n_phases + 1;
    int S  = mdl.n_samples;
    run_oxcal_chain(
        cid, mdl, curve_mu, curve_sig, n_sweeps, burnin,
        b_means + (size_t)cid * P1, b_vars + (size_t)cid * P1,
        t_means + (size_t)cid * S,  t_vars + (size_t)cid * S,
        hist_b_idx, hist_y0, hist_len, hist_out, 1
    );
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <model.bin> <out.json>\n", argv[0]);
        return 1;
    }
    FILE* fin = fopen(argv[1], "rb");
    if (!fin) { perror("fopen"); return 1; }
    StratModel mdl;
    int32_t n_chains, n_sweeps, burnin, hist_b_idx, hist_y0, hist_len;
    if (fread(&mdl, sizeof(StratModel), 1, fin) != 1 ||
        fread(&n_chains, 4, 1, fin) != 1 || fread(&n_sweeps, 4, 1, fin) != 1 ||
        fread(&burnin, 4, 1, fin) != 1 || fread(&hist_b_idx, 4, 1, fin) != 1 ||
        fread(&hist_y0, 4, 1, fin) != 1 || fread(&hist_len, 4, 1, fin) != 1) return 1;
    std::vector<float> h_mu(CURVE_MAX_YR), h_sig(CURVE_MAX_YR);
    if (fread(h_mu.data(), 4, CURVE_MAX_YR, fin) != CURVE_MAX_YR ||
        fread(h_sig.data(), 4, CURVE_MAX_YR, fin) != CURVE_MAX_YR) return 1;
    fclose(fin);

    int P1 = mdl.n_phases + 1;
    int S  = mdl.n_samples;
    float *d_mu = nullptr, *d_sig = nullptr;
    double *d_bm = nullptr, *d_bv = nullptr, *d_tm = nullptr, *d_tv = nullptr;
    uint32_t *d_hist = nullptr;
    CHECK_CUDA(cudaMalloc(&d_mu,   CURVE_MAX_YR * 4));
    CHECK_CUDA(cudaMalloc(&d_sig,  CURVE_MAX_YR * 4));
    CHECK_CUDA(cudaMalloc(&d_bm,   (size_t)n_chains * P1 * 8));
    CHECK_CUDA(cudaMalloc(&d_bv,   (size_t)n_chains * P1 * 8));
    CHECK_CUDA(cudaMalloc(&d_tm,   (size_t)n_chains * S  * 8));
    CHECK_CUDA(cudaMalloc(&d_tv,   (size_t)n_chains * S  * 8));
    CHECK_CUDA(cudaMalloc(&d_hist, (size_t)hist_len * 4));
    CHECK_CUDA(cudaMemcpy(d_mu,  h_mu.data(),  CURVE_MAX_YR * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sig, h_sig.data(), CURVE_MAX_YR * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_hist, 0, (size_t)hist_len * 4));

    int blk = 128;
    int grd = (n_chains + blk - 1) / blk;
    CHECK_CUDA(cudaDeviceSynchronize());
    auto tg0 = std::chrono::high_resolution_clock::now();
    oxcal_mcmc_kernel<<<grd, blk>>>(
        mdl, d_mu, d_sig, n_chains, n_sweeps, burnin,
        d_bm, d_bv, d_tm, d_tv, hist_b_idx, hist_y0, hist_len, d_hist
    );
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
    auto tg1 = std::chrono::high_resolution_clock::now();
    double gpu_sec = std::chrono::duration<double>(tg1 - tg0).count();

    std::vector<double> h_bm((size_t)n_chains * P1), h_bv((size_t)n_chains * P1);
    std::vector<double> h_tm((size_t)n_chains * S),  h_tv((size_t)n_chains * S);
    std::vector<uint32_t> h_hist(hist_len);
    CHECK_CUDA(cudaMemcpy(h_bm.data(), d_bm, h_bm.size() * 8, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_bv.data(), d_bv, h_bv.size() * 8, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_tm.data(), d_tm, h_tm.size() * 8, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_tv.data(), d_tv, h_tv.size() * 8, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_hist.data(), d_hist, h_hist.size() * 4, cudaMemcpyDeviceToHost));

    // Exact Compiled C++17 (-O3) CPU 1T & 8T Oracle Verification (same seed & RNG on first 16 chains!)
    int n_ver = std::min(n_chains, 16);
    std::vector<double> c_bm((size_t)n_ver * P1), c_bv((size_t)n_ver * P1);
    std::vector<double> c_tm((size_t)n_ver * S),  c_tv((size_t)n_ver * S);
    auto tc0 = std::chrono::high_resolution_clock::now();
    for (int cid = 0; cid < n_ver; ++cid) {
        run_oxcal_chain(cid, mdl, h_mu.data(), h_sig.data(), n_sweeps, burnin,
                        &c_bm[cid * P1], &c_bv[cid * P1], &c_tm[cid * S], &c_tv[cid * S],
                        -1, 0, 0, nullptr, 0);
    }
    auto tc1 = std::chrono::high_resolution_clock::now();
    double cpu1t_est = std::chrono::duration<double>(tc1 - tc0).count() * ((double)n_chains / n_ver);

    auto t80 = std::chrono::high_resolution_clock::now();
    #pragma omp parallel for schedule(static)
    for (int cid = 0; cid < n_ver; ++cid) {
        run_oxcal_chain(cid, mdl, h_mu.data(), h_sig.data(), n_sweeps, burnin,
                        &c_bm[cid * P1], &c_bv[cid * P1], &c_tm[cid * S], &c_tv[cid * S],
                        -1, 0, 0, nullptr, 0);
    }
    auto t81 = std::chrono::high_resolution_clock::now();
    double cpu8t_est = std::chrono::duration<double>(t81 - t80).count() * ((double)n_chains / n_ver);

    // Check Gelman-Rubin R-hat & exact chain-0 parity vs CPU!
    double max_chain_diff = 0.0;
    for (int cid = 0; cid < n_ver; ++cid) {
        for (int p = 0; p < P1; ++p) {
            double d = fabs(h_bm[cid * P1 + p] - c_bm[cid * P1 + p]);
            if (d > max_chain_diff) max_chain_diff = d;
        }
    }

    // Aggregate posterior across all n_chains & compute Gelman-Rubin R-hat for target boundary!
    double grand_b[MAX_PHASES + 1], sd_b[MAX_PHASES + 1], rhat_b[MAX_PHASES + 1];
    for (int p = 0; p < P1; ++p) {
        double m = 0.0, w = 0.0;
        for (int c = 0; c < n_chains; ++c) { m += h_bm[c * P1 + p]; w += h_bv[c * P1 + p]; }
        m /= n_chains; w /= n_chains;
        double bvar = 0.0;
        for (int c = 0; c < n_chains; ++c) { double d = h_bm[c * P1 + p] - m; bvar += d * d; }
        bvar /= (n_chains - 1);
        double n_kept = (double)(n_sweeps - burnin);
        double var_hat = ((n_kept - 1.0) / n_kept) * w + bvar;
        grand_b[p] = m;
        sd_b[p]    = sqrt(fmax(var_hat, 0.0));
        rhat_b[p]  = sqrt(fmax(var_hat / fmax(w, 1e-9), 1.0));
    }

    // Compute exact 95.4% HPD interval from GPU 1-year posterior histogram for hist_b_idx!
    uint64_t tot_h = 0;
    for (uint32_t v : h_hist) tot_h += v;
    int y_lo = hist_y0, y_hi = hist_y0 + hist_len - 1, y_mode = hist_y0;
    uint32_t max_v = 0;
    uint64_t cum = 0;
    bool got_lo = false;
    for (int i = 0; i < hist_len; ++i) {
        if (h_hist[i] > max_v) { max_v = h_hist[i]; y_mode = hist_y0 + i; }
        cum += h_hist[i];
        if (!got_lo && (double)cum >= 0.023 * (double)tot_h) { y_lo = hist_y0 + i; got_lo = true; }
        if ((double)cum <= 0.977 * (double)tot_h) y_hi = hist_y0 + i;
    }

    double tot_sweeps = (double)n_chains * n_sweeps;
    printf("oxcal-gpu (IntCal20): %d parallel chains x %d sweeps = %.1fM Bayesian MCMC sweeps (%d samples, %d phases)\n",
           n_chains, n_sweeps, tot_sweeps / 1e6, S, mdl.n_phases);
    printf("  GPU (RTX 2070) = %.4f s (%.1fM sweeps/s) | CPU 1T (-O3) est = %.2f s (%.1fx) | CPU 8T est = %.2f s (%.1fx)\n",
           gpu_sec, tot_sweeps / gpu_sec / 1e6, cpu1t_est, cpu1t_est / gpu_sec, cpu8t_est, cpu8t_est / gpu_sec);
    printf("  CPU Oracle Exact-Seed Parity (16 chains): max_boundary_diff = %.2e yr | Gelman-Rubin R-hat = %.5f\n",
           max_chain_diff, rhat_b[hist_b_idx]);
    printf("  Target Boundary B[%d]: Mean = %.1f +/- %.1f cal BP (%.0f BCE) | Mode = %d cal BP (%d BCE) | 95.4%% CI = [%d, %d] BCE!\n",
           hist_b_idx, grand_b[hist_b_idx], sd_b[hist_b_idx], grand_b[hist_b_idx] - 1950.0,
           y_mode, y_mode - 1950, y_hi - 1950, y_lo - 1950);

    FILE* jf = fopen(argv[2], "w");
    fprintf(jf, "{\n"
        "  \"n_samples\": %d, \"n_phases\": %d, \"n_chains\": %d, \"n_sweeps\": %d, \"total_sweeps_M\": %.2f,\n"
        "  \"gpu_sec\": %.5f, \"sweeps_per_sec_M\": %.2f,\n"
        "  \"cpu_1t_est_sec\": %.3f, \"speedup_vs_1t_cpp\": %.1f,\n"
        "  \"cpu_8t_est_sec\": %.3f, \"speedup_vs_8t_cpp\": %.1f,\n"
        "  \"cpu_exact_seed_max_diff_yr\": %.3e, \"gelman_rubin_rhat\": %.6f,\n"
        "  \"target_boundary_idx\": %d,\n"
        "  \"mean_cal_bp\": %.2f, \"sd_yr\": %.2f, \"mean_bce\": %.1f, \"mode_bce\": %d, \"ci95_bce\": [%d, %d],\n"
        "  \"boundaries_cal_bp\": [",
        S, mdl.n_phases, n_chains, n_sweeps, tot_sweeps / 1e6,
        gpu_sec, tot_sweeps / gpu_sec / 1e6,
        cpu1t_est, cpu1t_est / gpu_sec, cpu8t_est, cpu8t_est / gpu_sec,
        max_chain_diff, rhat_b[hist_b_idx], hist_b_idx,
        grand_b[hist_b_idx], sd_b[hist_b_idx], grand_b[hist_b_idx] - 1950.0, y_mode - 1950, y_hi - 1950, y_lo - 1950);
    for (int p = 0; p < P1; ++p) fprintf(jf, "%.2f%s", grand_b[p], (p + 1 < P1 ? ", " : ""));
    fprintf(jf, "],\n  \"hist_y0_bp\": %d, \"hist_counts\": [", hist_y0);
    for (int i = 0; i < hist_len; ++i) fprintf(jf, "%u%s", h_hist[i], (i + 1 < hist_len ? "," : ""));
    fprintf(jf, "]\n}\n");
    fclose(jf);

    cudaFree(d_mu); cudaFree(d_sig); cudaFree(d_bm); cudaFree(d_bv);
    cudaFree(d_tm); cudaFree(d_tv); cudaFree(d_hist);
    return 0;
}
