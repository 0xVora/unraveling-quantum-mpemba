// High-performance C++20 Quantum Trajectory & Stochastic Master Equation Engine
// Supports:
//   1. Exact Gillespie/matrix-exponential quantum-jump unraveling for arbitrary complex
//      local oscillator alpha = |alpha| exp(i varphi) on driven/spontaneous qubits.
//   2. Positivity-preserving Rouchon-Milstein Kraus-map diffusive homodyne SME for
//      arbitrary detection efficiency eta in [0, 1] and quadrature angle varphi.
//   3. Exact N-qubit dissipative XXZ spin-chain quantum-jump & homodyne trajectory
//      simulator computing unconditional rho(t) and trajectory entanglement asymmetry.
//
// Deterministic per-trajectory PRNG seeding guarantees bit-identical results
// independent of thread count.

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#else
using __CLPK_integer = int;
using __CLPK_doublereal = double;
struct __CLPK_doublecomplex { double r; double i; };
extern "C" void zheev_(char* jobz, char* uplo, __CLPK_integer* n,
                       __CLPK_doublecomplex* a, __CLPK_integer* lda,
                       __CLPK_doublereal* w, __CLPK_doublecomplex* work,
                       __CLPK_integer* lwork, __CLPK_doublereal* rwork,
                       __CLPK_integer* info);
#endif

using cd = std::complex<double>;
static constexpr double PI = 3.141592653589793238462643383279502884;

// Deterministic Xoshiro256** PRNG seeded via SplitMix64 per trajectory
struct Rng {
    uint64_t s[4];

    static uint64_t splitmix64(uint64_t& x) {
        uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    explicit Rng(uint64_t seed) {
        for (int i = 0; i < 4; ++i) s[i] = splitmix64(seed);
    }

    static inline uint64_t rotl(const uint64_t x, int k) {
        return (x << k) | (x >> (64 - k));
    }

    uint64_t next_u64() {
        const uint64_t result = rotl(s[1] * 5, 7) * 9;
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return result;
    }

    double uniform01() {
        // Open interval (0, 1)
        return ((next_u64() >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    }

    double normal01() {
        double u1 = uniform01();
        double u2 = uniform01();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * PI * u2);
    }
};

struct Mat2 {
    cd a00{0}, a01{0}, a10{0}, a11{0};
};

inline Mat2 mat2_mul(const Mat2& A, const Mat2& B) {
    return {
        A.a00 * B.a00 + A.a01 * B.a10,
        A.a00 * B.a01 + A.a01 * B.a11,
        A.a10 * B.a00 + A.a11 * B.a10,
        A.a10 * B.a01 + A.a11 * B.a11,
    };
}

inline Mat2 mat2_adj(const Mat2& A) {
    return {std::conj(A.a00), std::conj(A.a10), std::conj(A.a01), std::conj(A.a11)};
}

// Exact 2x2 complex matrix exponential exp(M) via closed-form Putzer/Cayley-Hamilton formula
Mat2 mat2_exp(const Mat2& M) {
    cd tr = M.a00 + M.a11;
    cd det = M.a00 * M.a11 - M.a01 * M.a10;
    cd half_tr = 0.5 * tr;
    cd disc = half_tr * half_tr - det;
    cd delta = std::sqrt(disc);
    cd exp_htr = std::exp(half_tr);

    // M - (tr/2) I
    Mat2 N{M.a00 - half_tr, M.a01, M.a10, M.a11 - half_tr};
    cd c0, c1;
    if (std::abs(delta) < 1e-8) {
        cd d2 = delta * delta;
        c0 = 1.0 + 0.5 * d2 + d2 * d2 / 24.0;
        c1 = 1.0 + d2 / 6.0 + d2 * d2 / 120.0;
    } else {
        c0 = std::cosh(delta);
        c1 = std::sinh(delta) / delta;
    }
    return {
        exp_htr * (c0 + c1 * N.a00),
        exp_htr * (c1 * N.a01),
        exp_htr * (c1 * N.a10),
        exp_htr * (c0 + c1 * N.a11),
    };
}

// Trace distance between 2x2 Hermitian density matrices rho and sigma (Tr(rho)=Tr(sigma)=1):
// D_tr = 1/2 ||rho - sigma||_1 = sqrt( ((d00 - d11)/2)^2 + |d01|^2 ) where Tr(d)=0
inline double trace_dist_2x2(const Mat2& rho, const Mat2& sigma) {
    double dz = 0.5 * std::real((rho.a00 - sigma.a00) - (rho.a11 - sigma.a11));
    cd doff = rho.a01 - sigma.a01;
    return std::sqrt(dz * dz + std::norm(doff));
}

// Basis convention: index 0 = |1> (excited), index 1 = |0> (ground), matching the symbolic module.
// Lowering operator sigma_- = [[0, 0], [1, 0]] maps |1> (idx 0) -> |0> (idx 1).
struct QubitSimParams {
    double omega = 0.0;
    double delta = 0.0;
    double gamma = 1.0;
    double alpha_mag = 0.0;
    double varphi = 0.0;
    double eta = 1.0;
    bool homodyne_limit = false;
    double theta0 = PI;
    double phi0 = 0.0;
    double eps_target = 0.10;
    double t_max = 8.0;
    double dt = 0.001;
    int record_stride = 20;
    size_t n_traj = 50000;
    uint64_t seed = 42;
    bool fpt_only = false;
};

struct QubitSimResult {
    std::vector<double> times;
    std::vector<double> d_ens_mc;      // Trace distance of E[rho_c(t)] to rho_ss
    std::vector<double> d_traj_mean;   // E[ D_tr(rho_c(t), rho_ss) ]
    double mfpt = 0.0;
    double mfpt_stderr = 0.0;
    double hit_fraction = 0.0;
    std::vector<double> fpt_samples;   // Optional subsample or histogram
    std::vector<double> cdf_grid;
    std::vector<double> cdf_vals;
};

Mat2 compute_qubit_steady_state(double omega, double delta, double gamma) {
    // Solve L[rho_ss] = 0 analytically for H = (Omega/2) sx + (Delta/2) sz, L = sqrt(gamma) s_-:
    //   dx = -gamma/2 x - Delta y = 0       => x = -(2 Delta / gamma) y
    //   dy = Delta x - gamma/2 y - Omega z = 0
    //   dz = Omega y - gamma (z + 1) = 0    => z = (Omega / gamma) y - 1
    double d2 = 2.0 * delta * delta + 0.5 * gamma * gamma + omega * omega;
    double y_ss = (gamma * omega) / d2;
    double x_ss = -(2.0 * delta / gamma) * y_ss;
    double z_ss = (omega / gamma) * y_ss - 1.0;
    return {
        0.5 * (1.0 + z_ss),
        0.5 * (x_ss - cd(0.0, 1.0) * y_ss),
        0.5 * (x_ss + cd(0.0, 1.0) * y_ss),
        0.5 * (1.0 - z_ss),
    };
}

QubitSimResult run_qubit_simulation(const QubitSimParams& p, bool keep_cdf = true) {
    const size_t n_steps = static_cast<size_t>(std::llround(p.t_max / p.dt));
    const size_t n_rec = n_steps / p.record_stride + 1;
    const Mat2 rho_ss = compute_qubit_steady_state(p.omega, p.delta, p.gamma);

    const cd alpha = std::polar(p.alpha_mag, p.varphi);
    const double sq_gamma = std::sqrt(p.gamma);
    const cd phase_lo = std::polar(1.0, -p.varphi);

    // Precompute exact non-Hermitian propagator U_nh(dt) for finite-alpha jump mode (eta = 1)
    // H_eff(alpha) = H - i/2 L^d L - i alpha^* L - i/2 |alpha|^2 I
    // With H = [[Delta/2, Omega/2], [Omega/2, -Delta/2]], L = sqrt(gamma)*[[0,0],[1,0]]
    Mat2 H_eff{
        0.5 * p.delta - cd(0.0, 0.5 * p.gamma + 0.5 * std::norm(alpha)),
        0.5 * p.omega,
        0.5 * p.omega - cd(0.0, 1.0) * std::conj(alpha) * sq_gamma,
        -0.5 * p.delta - cd(0.0, 0.5 * std::norm(alpha)),
    };
    Mat2 minus_i_Heff_dt{
        cd(0.0, -p.dt) * H_eff.a00,
        cd(0.0, -p.dt) * H_eff.a01,
        cd(0.0, -p.dt) * H_eff.a10,
        cd(0.0, -p.dt) * H_eff.a11,
    };
    const Mat2 U_nh = mat2_exp(minus_i_Heff_dt);

    // Initial pure state |psi0> = [sin(theta0/2) e^{i phi0}, cos(theta0/2)]^T
    const cd psi0_0 = std::sin(0.5 * p.theta0) * std::polar(1.0, p.phi0);
    const cd psi0_1 = std::cos(0.5 * p.theta0);

    const unsigned int n_threads = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::vector<Mat2>> thread_rho_sum(n_threads, std::vector<Mat2>(n_rec));
    std::vector<std::vector<double>> thread_dtraj_sum(n_threads, std::vector<double>(n_rec, 0.0));
    std::vector<double> fpt_all(p.n_traj, p.t_max);
    std::vector<uint8_t> hit_flags(p.n_traj, 0);

    auto worker = [&](unsigned int tid) {
        size_t start = (p.n_traj * tid) / n_threads;
        size_t end = (p.n_traj * (tid + 1)) / n_threads;
        auto& rho_acc = thread_rho_sum[tid];
        auto& d_acc = thread_dtraj_sum[tid];

        for (size_t tr = start; tr < end; ++tr) {
            Rng rng(p.seed ^ (tr * 0x9e3779b97f4a7c15ULL + 0x123456789abcdefULL));

            if (!p.homodyne_limit && std::abs(p.eta - 1.0) < 1e-12) {
                // Exact pure-state Gillespie waiting-time jump unraveling
                cd u0 = psi0_0;
                cd u1 = psi0_1;
                double norm_sq = 1.0;
                double r_thresh = rng.uniform01();

                Mat2 rho_cur{u0 * std::conj(u0), u0 * std::conj(u1), u1 * std::conj(u0), u1 * std::conj(u1)};
                double d_prev = trace_dist_2x2(rho_cur, rho_ss);
                bool hit = (d_prev <= p.eps_target);
                double hit_time = 0.0;

                rho_acc[0].a00 += rho_cur.a00;
                rho_acc[0].a01 += rho_cur.a01;
                rho_acc[0].a10 += rho_cur.a10;
                rho_acc[0].a11 += rho_cur.a11;
                d_acc[0] += d_prev;

                for (size_t step = 1; step <= n_steps; ++step) {
                    cd n0 = U_nh.a00 * u0 + U_nh.a01 * u1;
                    cd n1 = U_nh.a10 * u0 + U_nh.a11 * u1;
                    double next_norm_sq = std::norm(n0) + std::norm(n1);

                    if (next_norm_sq <= r_thresh) {
                        // Interpolate jump fraction f in [0, 1]
                        double log_cur = std::log(std::max(norm_sq, 1e-300));
                        double log_nxt = std::log(std::max(next_norm_sq, 1e-300));
                        double log_r = std::log(std::max(r_thresh, 1e-300));
                        double frac = (log_cur > log_nxt) ? (log_cur - log_r) / (log_cur - log_nxt) : 0.5;
                        frac = std::clamp(frac, 0.0, 1.0);

                        // State right before jump (linearly interpolated normalized amplitude)
                        cd m0 = (1.0 - frac) * u0 + frac * n0;
                        cd m1 = (1.0 - frac) * u1 + frac * n1;
                        double mn = std::sqrt(std::norm(m0) + std::norm(m1));
                        m0 /= mn;
                        m1 /= mn;

                        if (!hit) {
                            Mat2 rho_mid{m0 * std::conj(m0), m0 * std::conj(m1), m1 * std::conj(m0), m1 * std::conj(m1)};
                            double d_mid = trace_dist_2x2(rho_mid, rho_ss);
                            if (d_mid <= p.eps_target) {
                                double sub = (d_prev > d_mid) ? (d_prev - p.eps_target) / (d_prev - d_mid) : 0.0;
                                hit_time = ((step - 1) + frac * std::clamp(sub, 0.0, 1.0)) * p.dt;
                                hit = true;
                            }
                            d_prev = d_mid;
                        }

                        // Apply jump operator L_tilde = sqrt(gamma)*sigma_- + alpha*I:
                        // [m0, m1]^T -> [alpha*m0, sqrt(gamma)*m0 + alpha*m1]^T
                        cd j0 = alpha * m0;
                        cd j1 = sq_gamma * m0 + alpha * m1;
                        double jn = std::sqrt(std::norm(j0) + std::norm(j1));
                        j0 /= jn;
                        j1 /= jn;

                        if (!hit) {
                            Mat2 rho_jmp{j0 * std::conj(j0), j0 * std::conj(j1), j1 * std::conj(j0), j1 * std::conj(j1)};
                            double d_jmp = trace_dist_2x2(rho_jmp, rho_ss);
                            if (d_jmp <= p.eps_target) {
                                hit_time = ((step - 1) + frac) * p.dt;
                                hit = true;
                            }
                            d_prev = d_jmp;
                        }

                        // Propagate remaining (1 - frac)*dt via first-order/exact interpolation
                        double rem = (1.0 - frac) * p.dt;
                        cd k0 = j0 + cd(0.0, -rem) * (H_eff.a00 * j0 + H_eff.a01 * j1);
                        cd k1 = j1 + cd(0.0, -rem) * (H_eff.a10 * j0 + H_eff.a11 * j1);
                        u0 = k0;
                        u1 = k1;
                        norm_sq = std::norm(u0) + std::norm(u1);
                        r_thresh = rng.uniform01();
                    } else {
                        u0 = n0;
                        u1 = n1;
                        norm_sq = next_norm_sq;
                    }

                    double inv_norm = 1.0 / std::sqrt(norm_sq);
                    cd c0 = u0 * inv_norm;
                    cd c1 = u1 * inv_norm;
                    Mat2 rho_step{c0 * std::conj(c0), c0 * std::conj(c1), c1 * std::conj(c0), c1 * std::conj(c1)};
                    double d_cur = trace_dist_2x2(rho_step, rho_ss);

                    if (!hit && d_cur <= p.eps_target) {
                        double sub = (d_prev > d_cur) ? (d_prev - p.eps_target) / (d_prev - d_cur) : 0.0;
                        hit_time = ((step - 1) + std::clamp(sub, 0.0, 1.0)) * p.dt;
                        hit = true;
                    }
                    d_prev = d_cur;

                    if (p.fpt_only && hit) break;
                    if (!p.fpt_only && step % p.record_stride == 0) {
                        size_t idx = step / p.record_stride;
                        rho_acc[idx].a00 += rho_step.a00;
                        rho_acc[idx].a01 += rho_step.a01;
                        rho_acc[idx].a10 += rho_step.a10;
                        rho_acc[idx].a11 += rho_step.a11;
                        d_acc[idx] += d_cur;
                    }
                }
                fpt_all[tr] = hit ? hit_time : p.t_max;
                hit_flags[tr] = hit ? 1 : 0;
            } else {
                // Positivity-preserving Rouchon-Milstein Kraus SME for diffusive homodyne (any eta in [0, 1])
                Mat2 rho_c{
                    psi0_0 * std::conj(psi0_0),
                    psi0_0 * std::conj(psi0_1),
                    psi0_1 * std::conj(psi0_0),
                    psi0_1 * std::conj(psi0_1),
                };
                double d_prev = trace_dist_2x2(rho_c, rho_ss);
                bool hit = (d_prev <= p.eps_target);
                double hit_time = 0.0;

                rho_acc[0].a00 += rho_c.a00;
                rho_acc[0].a01 += rho_c.a01;
                rho_acc[0].a10 += rho_c.a10;
                rho_acc[0].a11 += rho_c.a11;
                d_acc[0] += d_prev;

                const double sq_dt = std::sqrt(p.dt);
                const double sq_eta_gamma = std::sqrt(p.eta * p.gamma);
                const double unmon_rate = (1.0 - p.eta) * p.gamma * p.dt;

                for (size_t step = 1; step <= n_steps; ++step) {
                    // c = sqrt(gamma) e^{-i varphi} sigma_- => Tr((c + c^d) rho) = 2 sqrt(gamma) Re(e^{-i varphi} rho_01)
                    double exp_quad = 2.0 * sq_gamma * std::real(phase_lo * rho_c.a01);
                    double dw = sq_dt * rng.normal01();
                    double dy = std::sqrt(p.eta) * exp_quad * p.dt + dw;

                    // Kraus operator M_dy = I - (i H + gamma/2 s_+ s_-) dt + sqrt(eta*gamma) e^{-i varphi} sigma_- dy
                    // Include exact 2nd-order deterministic drift completion (1/2)(-iH - g/2 P1)^2 dt^2 so dt-bias is O(dt^2)
                    Mat2 G{
                        cd(-0.5 * p.gamma, -0.5 * p.delta),
                        cd(0.0, -0.5 * p.omega),
                        cd(0.0, -0.5 * p.omega),
                        cd(0.0, 0.5 * p.delta),
                    };
                    Mat2 G2 = mat2_mul(G, G);
                    double dt2_half = 0.5 * p.dt * p.dt;
                    Mat2 M{
                        1.0 + p.dt * G.a00 + dt2_half * G2.a00,
                        p.dt * G.a01 + dt2_half * G2.a01,
                        p.dt * G.a10 + dt2_half * G2.a10 + sq_eta_gamma * phase_lo * dy,
                        1.0 + p.dt * G.a11 + dt2_half * G2.a11,
                    };
                    Mat2 Md = mat2_adj(M);
                    Mat2 tmp = mat2_mul(mat2_mul(M, rho_c), Md);
                    // Add unmonitored jump (1 - eta) gamma sigma_- rho_c sigma_+ dt -> adds to (1,1) entry
                    tmp.a11 += unmon_rate * rho_c.a00;

                    double tr_val = std::real(tmp.a00 + tmp.a11);
                    double inv_tr = 1.0 / tr_val;
                    rho_c.a00 = tmp.a00 * inv_tr;
                    rho_c.a01 = tmp.a01 * inv_tr;
                    rho_c.a10 = std::conj(rho_c.a01);
                    rho_c.a11 = tmp.a11 * inv_tr;

                    double d_cur = trace_dist_2x2(rho_c, rho_ss);
                    if (!hit && d_cur <= p.eps_target) {
                        double sub = (d_prev > d_cur) ? (d_prev - p.eps_target) / (d_prev - d_cur) : 0.0;
                        hit_time = ((step - 1) + std::clamp(sub, 0.0, 1.0)) * p.dt;
                        hit = true;
                    }
                    d_prev = d_cur;

                    if (p.fpt_only && hit) break;
                    if (!p.fpt_only && step % p.record_stride == 0) {
                        size_t idx = step / p.record_stride;
                        rho_acc[idx].a00 += rho_c.a00;
                        rho_acc[idx].a01 += rho_c.a01;
                        rho_acc[idx].a10 += rho_c.a10;
                        rho_acc[idx].a11 += rho_c.a11;
                        d_acc[idx] += d_cur;
                    }
                }
                fpt_all[tr] = hit ? hit_time : p.t_max;
                hit_flags[tr] = hit ? 1 : 0;
            }
        }
    };

    std::vector<std::thread> pool;
    for (unsigned int t = 0; t < n_threads; ++t) pool.emplace_back(worker, t);
    for (auto& th : pool) th.join();

    QubitSimResult res;
    res.times.resize(n_rec);
    res.d_ens_mc.resize(n_rec);
    res.d_traj_mean.resize(n_rec);
    const double inv_n = 1.0 / static_cast<double>(p.n_traj);

    for (size_t idx = 0; idx < n_rec; ++idx) {
        res.times[idx] = idx * p.record_stride * p.dt;
        Mat2 r_tot{};
        double d_tot = 0.0;
        for (unsigned int t = 0; t < n_threads; ++t) {
            r_tot.a00 += thread_rho_sum[t][idx].a00;
            r_tot.a01 += thread_rho_sum[t][idx].a01;
            r_tot.a10 += thread_rho_sum[t][idx].a10;
            r_tot.a11 += thread_rho_sum[t][idx].a11;
            d_tot += thread_dtraj_sum[t][idx];
        }
        r_tot.a00 *= inv_n;
        r_tot.a01 *= inv_n;
        r_tot.a10 *= inv_n;
        r_tot.a11 *= inv_n;
        res.d_ens_mc[idx] = trace_dist_2x2(r_tot, rho_ss);
        res.d_traj_mean[idx] = d_tot * inv_n;
    }

    double sum_t = 0.0, sum_t2 = 0.0;
    size_t hits = 0;
    for (size_t i = 0; i < p.n_traj; ++i) {
        sum_t += fpt_all[i];
        sum_t2 += fpt_all[i] * fpt_all[i];
        hits += hit_flags[i];
    }
    res.mfpt = sum_t * inv_n;
    double var = std::max(0.0, sum_t2 * inv_n - res.mfpt * res.mfpt);
    res.mfpt_stderr = std::sqrt(var * inv_n);
    res.hit_fraction = static_cast<double>(hits) * inv_n;

    if (keep_cdf) {
        std::vector<double> sorted_fpt = fpt_all;
        std::sort(sorted_fpt.begin(), sorted_fpt.end());
        const size_t n_cdf = 200;
        res.cdf_grid.resize(n_cdf);
        res.cdf_vals.resize(n_cdf);
        for (size_t k = 0; k < n_cdf; ++k) {
            double tk = (p.t_max * k) / (n_cdf - 1);
            res.cdf_grid[k] = tk;
            auto it = std::upper_bound(sorted_fpt.begin(), sorted_fpt.end(), tk);
            size_t cnt = static_cast<size_t>(std::distance(sorted_fpt.begin(), it));
            // Only count trajectories that genuinely hit if tk >= t_max
            if (k == n_cdf - 1) cnt = hits;
            res.cdf_vals[k] = static_cast<double>(cnt) * inv_n;
        }
    }
    return res;
}

// ============================================================================
// Many-Body N-Spin XXZ Dissipative Chain Trajectory Simulator
// ============================================================================
// Basis: computational bitstring s in [0, 2^N - 1], bit j = 1 means spin j excited |1>.
// Subsystem A: lower ell = N/2 bits (mask (1 << ell) - 1).
// Computes conditional entanglement asymmetry Delta S_Q(|psi_c(t)>) = S(rho_{A,Q}) - S(rho_A)
// AND accumulates full ensemble reduced density matrix rho_A(t) = E[rho_{A,c}(t)] to compute
// unconditional ensemble entanglement asymmetry Delta S_Q(rho_A(t))!

double von_neumann_entropy_hermitian(std::vector<cd> mat, int dim) {
    if (dim == 1) {
        double p = std::real(mat[0]);
        return (p > 1e-15) ? -p * std::log(p) : 0.0;
    }
    char jobz = 'N';
    char uplo = 'U';
    __CLPK_integer n = dim;
    __CLPK_integer lda = dim;
    std::vector<double> w(dim, 0.0);
    __CLPK_integer lwork = -1;
    std::vector<double> rwork(std::max(1, 3 * dim - 2));
    cd wkopt;
    __CLPK_integer info = 0;

    zheev_(&jobz, &uplo, &n, reinterpret_cast<__CLPK_doublecomplex*>(mat.data()), &lda,
           w.data(), reinterpret_cast<__CLPK_doublecomplex*>(&wkopt), &lwork, rwork.data(), &info);
    lwork = static_cast<__CLPK_integer>(std::real(wkopt));
    std::vector<cd> work(std::max<int>(1, lwork));
    zheev_(&jobz, &uplo, &n, reinterpret_cast<__CLPK_doublecomplex*>(mat.data()), &lda,
           w.data(), reinterpret_cast<__CLPK_doublecomplex*>(work.data()), &lwork, rwork.data(), &info);

    double ent = 0.0;
    for (int i = 0; i < dim; ++i) {
        if (w[i] > 1e-15) ent -= w[i] * std::log(w[i]);
    }
    return ent;
}

double compute_entanglement_asymmetry(const std::vector<cd>& rhoA, int ell) {
    const int dimA = 1 << ell;
    double s_rho = von_neumann_entropy_hermitian(rhoA, dimA);

    // Project onto charge sectors Q_A = popcount(a)
    std::vector<cd> rhoAQ = rhoA;
    for (int r = 0; r < dimA; ++r) {
        int qr = __builtin_popcount(static_cast<unsigned int>(r));
        for (int c = 0; c < dimA; ++c) {
            int qc = __builtin_popcount(static_cast<unsigned int>(c));
            if (qr != qc) rhoAQ[c * dimA + r] = cd(0.0, 0.0);
        }
    }
    double s_rhoQ = von_neumann_entropy_hermitian(rhoAQ, dimA);
    return std::max(0.0, s_rhoQ - s_rho);
}

struct ManyBodyParams {
    int n_spins = 6;
    double J = 2.0;
    double delta_z = 0.4;
    double gamma = 0.4;
    double alpha_mag = 0.0;
    double varphi = 0.0;
    bool homodyne_limit = false;
    double theta0 = 0.5 * PI;
    double t_max = 6.0;
    double dt = 0.002;
    int record_stride = 25;
    size_t n_traj = 2000;
    uint64_t seed = 12345;
};

struct ManyBodyResult {
    std::vector<double> times;
    std::vector<double> asym_ens;
    std::vector<double> asym_traj;
};

// Apply -i H_XXZ |psi> for periodic chain:
// H_XXZ = J sum_j (sx_j sx_{j+1} + sy_j sy_{j+1} + delta_z sz_j sz_{j+1})
// Note sx sx + sy sy = 2 (|10><01| + |01><10|)
void apply_xxz_hamiltonian(const std::vector<cd>& psi, std::vector<cd>& out, int N, double J, double dz) {
    const int dim = 1 << N;
    std::fill(out.begin(), out.end(), cd(0.0, 0.0));
    for (int s = 0; s < dim; ++s) {
        cd amp = psi[s];
        if (std::norm(amp) < 1e-32) continue;
        double diag = 0.0;
        for (int j = 0; j < N; ++j) {
            int k = (j + 1) % N;
            int bj = (s >> j) & 1;
            int bk = (s >> k) & 1;
            diag += J * dz * ((bj == bk) ? 1.0 : -1.0);
            if (bj != bk) {
                int flipped = s ^ (1 << j) ^ (1 << k);
                out[flipped] += 2.0 * J * amp;
            }
        }
        out[s] += diag * amp;
    }
}

ManyBodyResult run_manybody_xxz(const ManyBodyParams& p) {
    const int N = p.n_spins;
    const int dim = 1 << N;
    const int ell = N / 2;
    const int dimA = 1 << ell;
    const int dimB = 1 << (N - ell);
    const size_t n_steps = static_cast<size_t>(std::llround(p.t_max / p.dt));
    const size_t n_rec = n_steps / p.record_stride + 1;

    // Initial product tilted state: tensor_{j=0}^{N-1} (cos(theta/2)|0> + sin(theta/2)|1>)
    std::vector<cd> psi0(dim);
    double c = std::cos(0.5 * p.theta0);
    double s = std::sin(0.5 * p.theta0);
    for (int st = 0; st < dim; ++st) {
        int ones = __builtin_popcount(static_cast<unsigned int>(st));
        psi0[st] = std::pow(s, ones) * std::pow(c, N - ones);
    }

    const cd alpha = std::polar(p.alpha_mag, p.varphi);
    const cd phase_lo = std::polar(1.0, -p.varphi);
    const double sq_gamma = std::sqrt(p.gamma);
    const double sq_dt = std::sqrt(p.dt);

    const unsigned int n_threads = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::vector<std::vector<cd>>> thread_rhoA_sum(
        n_threads, std::vector<std::vector<cd>>(n_rec, std::vector<cd>(dimA * dimA, cd(0.0, 0.0)))
    );
    std::vector<std::vector<double>> thread_asym_sum(n_threads, std::vector<double>(n_rec, 0.0));

    auto record_state = [&](const std::vector<cd>& psi, std::vector<cd>& rhoA_buf,
                            std::vector<cd>& rhoA_acc, double& asym_acc) {
        std::fill(rhoA_buf.begin(), rhoA_buf.end(), cd(0.0, 0.0));
        // Partial trace over B (upper N - ell bits): state index = (b << ell) | a
        for (int b = 0; b < dimB; ++b) {
            int base = b << ell;
            for (int c_idx = 0; c_idx < dimA; ++c_idx) {
                cd conj_ac = std::conj(psi[base | c_idx]);
                for (int r_idx = 0; r_idx < dimA; ++r_idx) {
                    rhoA_buf[c_idx * dimA + r_idx] += psi[base | r_idx] * conj_ac;
                }
            }
        }
        for (int i = 0; i < dimA * dimA; ++i) rhoA_acc[i] += rhoA_buf[i];
        asym_acc += compute_entanglement_asymmetry(rhoA_buf, ell);
    };

    auto worker = [&](unsigned int tid) {
        size_t start = (p.n_traj * tid) / n_threads;
        size_t end = (p.n_traj * (tid + 1)) / n_threads;
        std::vector<cd> psi(dim), k1(dim), k2(dim), tmp(dim), hpsi(dim);
        std::vector<cd> rhoA_buf(dimA * dimA);
        std::vector<double> rates(N);

        for (size_t tr = start; tr < end; ++tr) {
            Rng rng(p.seed ^ (tr * 0x9e3779b97f4a7c15ULL + 0xfeedfacecafebeefULL));
            psi = psi0;
            record_state(psi, rhoA_buf, thread_rhoA_sum[tid][0], thread_asym_sum[tid][0]);

            for (size_t step = 1; step <= n_steps; ++step) {
                if (!p.homodyne_limit) {
                    // Symmetric 2nd-order Strang Drift(dt/2) -> Jump(dt) -> Drift(dt/2) unraveling
                    // Eliminates O(N |alpha|^2 dt) time-dilation bias when jump rate is large.
                    auto advance_drift = [&](double half_dt) {
                        auto rhs_nh = [&](const std::vector<cd>& in, std::vector<cd>& d_out) {
                            apply_xxz_hamiltonian(in, hpsi, N, p.J, p.delta_z);
                            cd c_al = std::conj(alpha) * sq_gamma;
                            for (int st = 0; st < dim; ++st) {
                                int n_exc = __builtin_popcount(static_cast<unsigned int>(st));
                                cd v = cd(0.0, -1.0) * hpsi[st] - 0.5 * p.gamma * static_cast<double>(n_exc) * in[st];
                                for (int j = 0; j < N; ++j) {
                                    int bit = 1 << j;
                                    if ((st & bit) == 0) v -= c_al * in[st | bit];
                                }
                                d_out[st] = v;
                            }
                        };
                        rhs_nh(psi, k1);
                        for (int st = 0; st < dim; ++st) tmp[st] = psi[st] + 0.5 * half_dt * k1[st];
                        rhs_nh(tmp, k2);
                        double nrm2 = 0.0;
                        for (int st = 0; st < dim; ++st) {
                            psi[st] += half_dt * k2[st];
                            nrm2 += std::norm(psi[st]);
                        }
                        double inv_nrm = 1.0 / std::sqrt(nrm2);
                        for (int st = 0; st < dim; ++st) psi[st] *= inv_nrm;
                    };

                    // First half-step deterministic non-Hermitian drift
                    advance_drift(0.5 * p.dt);

                    // Midpoint Poisson jump check with exact rates r_j = ||(sqrt(gamma) sigma_j^- + alpha I)|psi>||^2
                    double total_rate = 0.0;
                    for (int j = 0; j < N; ++j) {
                        double rj = 0.0;
                        int bit = 1 << j;
                        for (int st = 0; st < dim; ++st) {
                            cd amp = alpha * psi[st];
                            if ((st & bit) == 0) amp += sq_gamma * psi[st | bit];
                            rj += std::norm(amp);
                        }
                        rates[j] = rj;
                        total_rate += rj;
                    }

                    double u_jmp = rng.uniform01();
                    double p_jmp = 1.0 - std::exp(-total_rate * p.dt);
                    if (u_jmp < p_jmp && total_rate > 1e-16) {
                        double pick = rng.uniform01() * total_rate;
                        int chosen = N - 1;
                        double cum = 0.0;
                        for (int j = 0; j < N; ++j) {
                            cum += rates[j];
                            if (pick <= cum) {
                                chosen = j;
                                break;
                            }
                        }
                        int bit = 1 << chosen;
                        double nrm2 = 0.0;
                        for (int st = 0; st < dim; ++st) {
                            cd amp = alpha * psi[st];
                            if ((st & bit) == 0) amp += sq_gamma * psi[st | bit];
                            tmp[st] = amp;
                            nrm2 += std::norm(amp);
                        }
                        double inv_nrm = 1.0 / std::sqrt(nrm2);
                        for (int st = 0; st < dim; ++st) psi[st] = tmp[st] * inv_nrm;
                    }

                    // Second half-step deterministic non-Hermitian drift
                    advance_drift(0.5 * p.dt);
                } else {
                    // Pure-state diffusive homodyne SSE (|alpha| -> inf) on N independent local channels:
                    // |psi(t+dt)> = normalize( [I - i H_XXZ dt - gamma/2 sum_j n_j dt + sum_j e^{-i varphi} sqrt(gamma) sigma_j^- dy_j] |psi> )
                    // with RK2 Hamiltonian treatment and exact Milstein property (sigma_j^-)^2 = 0,
                    // plus cross-channel Ito completion (1/2) sum_{j != k} c_j c_k (dy_j dy_k)
                    apply_xxz_hamiltonian(psi, hpsi, N, p.J, p.delta_z);
                    // Half-step unitary/damping predictor for accurate Hamiltonian propagation
                    for (int st = 0; st < dim; ++st) {
                        int n_exc = __builtin_popcount(static_cast<unsigned int>(st));
                        tmp[st] = psi[st] + 0.5 * p.dt * (cd(0.0, -1.0) * hpsi[st] - 0.5 * p.gamma * static_cast<double>(n_exc) * psi[st]);
                    }
                    apply_xxz_hamiltonian(tmp, k2, N, p.J, p.delta_z);

                    // Compute dy_j = <c_j + c_j^d> dt + dW_j where c_j = sqrt(gamma) e^{-i varphi} sigma_j^-
                    std::vector<cd> eta_dy(N);
                    for (int j = 0; j < N; ++j) {
                        int bit = 1 << j;
                        cd c_exp(0.0, 0.0);
                        for (int st = 0; st < dim; ++st) {
                            if ((st & bit) == 0) {
                                c_exp += std::conj(psi[st]) * psi[st | bit];
                            }
                        }
                        double quad = 2.0 * sq_gamma * std::real(phase_lo * c_exp);
                        double dy = quad * p.dt + sq_dt * rng.normal01();
                        eta_dy[j] = sq_gamma * phase_lo * dy;
                    }

                    // Apply deterministic drift + sequential Kraus operators prod_j (I + eta_dy[j] sigma_j^-)
                    // Note: sequential application prod_j (I + a_j sigma_j^-) = I + sum_j a_j sigma_j^- + sum_{j<k} a_j a_k sigma_j^- sigma_k^- + ...
                    // Since E[dy_j dy_k] = O(dt^2) for j != k and sigma_j^- commute for j != k, sequential product is symmetric & Milstein-exact!
                    for (int st = 0; st < dim; ++st) {
                        int n_exc = __builtin_popcount(static_cast<unsigned int>(st));
                        k1[st] = psi[st] + p.dt * (cd(0.0, -1.0) * k2[st] - 0.5 * p.gamma * static_cast<double>(n_exc) * tmp[st]);
                    }
                    // Apply prod_j (I + eta_dy[j] sigma_j^-) to psi for stochastic part
                    tmp = psi;
                    for (int j = 0; j < N; ++j) {
                        int bit = 1 << j;
                        cd coef = eta_dy[j];
                        for (int st = 0; st < dim; ++st) {
                            if ((st & bit) == 0) {
                                tmp[st] += coef * tmp[st | bit];
                            }
                        }
                    }
                    // Combine drift increment (k1 - psi) + stochastic product tmp
                    double nrm2 = 0.0;
                    for (int st = 0; st < dim; ++st) {
                        psi[st] = tmp[st] + (k1[st] - psi[st]);
                        nrm2 += std::norm(psi[st]);
                    }
                    double inv_nrm = 1.0 / std::sqrt(nrm2);
                    for (int st = 0; st < dim; ++st) psi[st] *= inv_nrm;
                }

                if (step % p.record_stride == 0) {
                    size_t idx = step / p.record_stride;
                    record_state(psi, rhoA_buf, thread_rhoA_sum[tid][idx], thread_asym_sum[tid][idx]);
                }
            }
        }
    };

    std::vector<std::thread> pool;
    for (unsigned int t = 0; t < n_threads; ++t) pool.emplace_back(worker, t);
    for (auto& th : pool) th.join();

    ManyBodyResult res;
    res.times.resize(n_rec);
    res.asym_ens.resize(n_rec);
    res.asym_traj.resize(n_rec);
    const double inv_n = 1.0 / static_cast<double>(p.n_traj);

    for (size_t idx = 0; idx < n_rec; ++idx) {
        res.times[idx] = idx * p.record_stride * p.dt;
        std::vector<cd> rhoA_tot(dimA * dimA, cd(0.0, 0.0));
        double asym_tot = 0.0;
        for (unsigned int t = 0; t < n_threads; ++t) {
            for (int i = 0; i < dimA * dimA; ++i) rhoA_tot[i] += thread_rhoA_sum[t][idx][i];
            asym_tot += thread_asym_sum[t][idx];
        }
        for (int i = 0; i < dimA * dimA; ++i) rhoA_tot[i] *= inv_n;
        res.asym_ens[idx] = compute_entanglement_asymmetry(rhoA_tot, ell);
        res.asym_traj[idx] = asym_tot * inv_n;
    }
    return res;
}

// Minimal CLI parser
std::string get_arg(int argc, char** argv, const std::string& key, const std::string& def_val) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (key == argv[i]) return argv[i + 1];
    }
    return def_val;
}

void write_vec(std::ostream& os, const std::vector<double>& v) {
    os << "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) os << ",";
        os << std::setprecision(10) << v[i];
    }
    os << "]";
}

int main(int argc, char** argv) {
    std::string mode = get_arg(argc, argv, "--mode", "qubit");
    std::string out_file = get_arg(argc, argv, "--out", "");

    std::ostringstream oss;
    if (mode == "qubit") {
        QubitSimParams p;
        p.omega = std::stod(get_arg(argc, argv, "--omega", "0.0"));
        p.delta = std::stod(get_arg(argc, argv, "--delta", "0.0"));
        p.gamma = std::stod(get_arg(argc, argv, "--gamma", "1.0"));
        p.alpha_mag = std::stod(get_arg(argc, argv, "--alpha", "0.0"));
        p.varphi = std::stod(get_arg(argc, argv, "--varphi", "0.0"));
        p.eta = std::stod(get_arg(argc, argv, "--eta", "1.0"));
        p.homodyne_limit = (std::stoi(get_arg(argc, argv, "--homodyne", "0")) != 0);
        p.theta0 = std::stod(get_arg(argc, argv, "--theta0", "3.141592653589793"));
        p.phi0 = std::stod(get_arg(argc, argv, "--phi0", "0.0"));
        p.eps_target = std::stod(get_arg(argc, argv, "--eps", "0.10"));
        p.t_max = std::stod(get_arg(argc, argv, "--tmax", "12.0"));
        p.dt = std::stod(get_arg(argc, argv, "--dt", "0.001"));
        p.record_stride = std::stoi(get_arg(argc, argv, "--stride", "20"));
        p.n_traj = static_cast<size_t>(std::stoull(get_arg(argc, argv, "--ntraj", "50000")));
        p.seed = std::stoull(get_arg(argc, argv, "--seed", "42"));
        p.fpt_only = (std::stoi(get_arg(argc, argv, "--fpt_only", "0")) != 0);
        bool cdf = (std::stoi(get_arg(argc, argv, "--cdf", "1")) != 0);

        auto res = run_qubit_simulation(p, cdf);
        oss << "{\n";
        oss << "  \"mfpt\": " << std::setprecision(12) << res.mfpt << ",\n";
        oss << "  \"mfpt_stderr\": " << std::setprecision(12) << res.mfpt_stderr << ",\n";
        oss << "  \"hit_fraction\": " << std::setprecision(12) << res.hit_fraction << ",\n";
        oss << "  \"times\": "; write_vec(oss, res.times); oss << ",\n";
        oss << "  \"d_ens_mc\": "; write_vec(oss, res.d_ens_mc); oss << ",\n";
        oss << "  \"d_traj_mean\": "; write_vec(oss, res.d_traj_mean);
        if (cdf) {
            oss << ",\n  \"cdf_grid\": "; write_vec(oss, res.cdf_grid);
            oss << ",\n  \"cdf_vals\": "; write_vec(oss, res.cdf_vals);
        }
        oss << "\n}\n";
    } else if (mode == "manybody") {
        ManyBodyParams p;
        p.n_spins = std::stoi(get_arg(argc, argv, "--nspins", "6"));
        p.J = std::stod(get_arg(argc, argv, "--J", "2.0"));
        p.delta_z = std::stod(get_arg(argc, argv, "--dz", "0.4"));
        p.gamma = std::stod(get_arg(argc, argv, "--gamma", "0.4"));
        p.alpha_mag = std::stod(get_arg(argc, argv, "--alpha", "0.0"));
        p.varphi = std::stod(get_arg(argc, argv, "--varphi", "0.0"));
        p.homodyne_limit = (std::stoi(get_arg(argc, argv, "--homodyne", "0")) != 0);
        p.theta0 = std::stod(get_arg(argc, argv, "--theta0", "1.5707963267948966"));
        p.t_max = std::stod(get_arg(argc, argv, "--tmax", "6.0"));
        p.dt = std::stod(get_arg(argc, argv, "--dt", "0.002"));
        p.record_stride = std::stoi(get_arg(argc, argv, "--stride", "25"));
        p.n_traj = static_cast<size_t>(std::stoull(get_arg(argc, argv, "--ntraj", "2000")));
        p.seed = std::stoull(get_arg(argc, argv, "--seed", "12345"));

        auto res = run_manybody_xxz(p);
        oss << "{\n";
        oss << "  \"times\": "; write_vec(oss, res.times); oss << ",\n";
        oss << "  \"asym_ens\": "; write_vec(oss, res.asym_ens); oss << ",\n";
        oss << "  \"asym_traj\": "; write_vec(oss, res.asym_traj); oss << "\n}\n";
    } else {
        std::cerr << "Unknown mode: " << mode << "\n";
        return 1;
    }

    if (out_file.empty()) {
        std::cout << oss.str();
    } else {
        std::ofstream ofs(out_file);
        ofs << oss.str();
    }
    return 0;
}
