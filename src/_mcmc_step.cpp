/*
 * Fast C++ Metropolis step for the undirected ER Tsallis ensemble.
 *
 * Exposed to Python via pybind11.  Build with:
 *   python setup_ext.py build_ext --inplace
 *
 * The function signature mirrors tsallis._metropolis_er_undirected_step:
 *   metropolis_er_undirected_step(adj_matrix, current_L, theta, q, steps)
 *   -> new current_L
 *
 * Design notes
 * ------------
 * - Uses xoshiro256** as the PRNG.  It is 2-3x faster than mt19937 and
 *   passes all known statistical tests.  One instance per thread (thread_local)
 *   so the function is safe to call from joblib parallel workers.
 * - The adjacency matrix is int8, C-contiguous, modified in-place.
 * - Uniform random integers are produced with Lemire's fast debiased method
 *   to avoid a % n that would require a 64-bit division on every step.
 */

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

#include <cmath>
#include <cstdint>
#include <random>

namespace py = pybind11;

// ---------------------------------------------------------------------------
// xoshiro256** PRNG  (public domain, Blackman & Vigna 2018)
// ---------------------------------------------------------------------------

struct Xoshiro256ss {
    uint64_t s[4];

    explicit Xoshiro256ss(uint64_t seed = 0) {
        // Seed via SplitMix64 to avoid a zero-state
        auto sm = [](uint64_t &x) -> uint64_t {
            x += 0x9e3779b97f4a7c15ULL;
            uint64_t z = x;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            return z ^ (z >> 31);
        };
        s[0] = sm(seed); s[1] = sm(seed);
        s[2] = sm(seed); s[3] = sm(seed);
    }

    inline uint64_t next() {
        const uint64_t result = rotl(s[1] * 5, 7) * 9;
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0]; s[3] ^= s[1];
        s[1] ^= s[2]; s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return result;
    }

    // Uniform in [0, 1)
    inline double uniform01() {
        return (next() >> 11) * (1.0 / (UINT64_C(1) << 53));
    }

    // Uniform integer in [0, n)  —  Lemire's nearly-divisionless method
    inline uint64_t randint(uint64_t n) {
        uint64_t x = next();
        __uint128_t m = static_cast<__uint128_t>(x) * n;
        uint64_t l = static_cast<uint64_t>(m);
        if (l < n) {
            uint64_t t = (-n) % n;
            while (l < t) { x = next(); m = static_cast<__uint128_t>(x) * n; l = static_cast<uint64_t>(m); }
        }
        return static_cast<uint64_t>(m >> 64);
    }

private:
    static inline uint64_t rotl(uint64_t x, int k) {
        return (x << k) | (x >> (64 - k));
    }
};

// One independent RNG per thread
static thread_local Xoshiro256ss tl_rng{std::random_device{}()};

// ---------------------------------------------------------------------------
// Core Metropolis loop
// ---------------------------------------------------------------------------

int64_t metropolis_er_undirected_step(
    py::array_t<int8_t, py::array::c_style | py::array::forcecast> adj_in,
    int64_t current_L,
    double theta,
    double q,
    int64_t steps
) {
    auto adj = adj_in.mutable_unchecked<2>();
    const int64_t n = adj.shape(0);
    auto &rng = tl_rng;

    for (int64_t step = 0; step < steps; ++step) {
        int64_t i = static_cast<int64_t>(rng.randint(n));
        int64_t j = static_cast<int64_t>(rng.randint(n));
        while (i == j)
            j = static_cast<int64_t>(rng.randint(n));
        if (i > j) std::swap(i, j);

        const int64_t delta = 1 - 2 * static_cast<int64_t>(adj(i, j));
        const double current_H  = theta * static_cast<double>(current_L);
        const double proposed_H = theta * static_cast<double>(current_L + delta);

        double ratio;
        if (q == 1.0) {
            ratio = std::exp(current_H - proposed_H);
        } else {
            const double num = 1.0 - (q - 1.0) * proposed_H;
            const double den = 1.0 - (q - 1.0) * current_H;
            ratio = (num >= 0.0 && den >= 0.0)
                        ? std::pow(num / den, 1.0 / (q - 1.0))
                        : 0.0;
        }

        if (rng.uniform01() < ratio) {
            adj(i, j) = static_cast<int8_t>(1 - adj(i, j));
            adj(j, i) = adj(i, j);
            current_L += delta;
        }
    }

    return current_L;
}

// ---------------------------------------------------------------------------
// Module
// ---------------------------------------------------------------------------

PYBIND11_MODULE(_mcmc_step, m) {
    m.doc() = "Fast C++ Metropolis step for undirected ER Tsallis ensemble";

    m.def(
        "metropolis_er_undirected_step",
        &metropolis_er_undirected_step,
        py::arg("adj_matrix"),
        py::arg("current_L"),
        py::arg("theta"),
        py::arg("q"),
        py::arg("steps"),
        R"doc(
Run `steps` Metropolis proposals for the undirected ER Tsallis ensemble.

Modifies adj_matrix in-place.  Returns updated edge count (current_L).

Uses xoshiro256** PRNG (thread-local) and Lemire integer sampling —
drop-in replacement for tsallis._metropolis_er_undirected_step.
        )doc"
    );
}
