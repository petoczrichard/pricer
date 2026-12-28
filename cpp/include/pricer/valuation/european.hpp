#pragma once

#include <pricer/domain/european.hpp>
#include <cstddef>
#include <span>
#include <utility>
#include <vector>

namespace pricer {

struct Analytical {};

struct MonteCarlo {
    std::uint64_t paths = 100'000;
    std::uint64_t seed = 42;
    bool antithetic = false;
    int threads = 0; // inherit engine setting
};

struct Batch {
    // ACT/365F years, spot for Black-Scholes or forward otherwise.
    // Bachelier takes absolute volatility, lognormal models take decimals.
    std::span<const double> strikes, maturities, underlyings, volatilities, rates;
    Model model;
    Side side = Side::call;
};

namespace valuation {

struct Inputs {
    double strike, maturity, underlying, volatility, rate;
};

struct Estimate {
    double price;
    double standard_error;
};

inline constexpr std::size_t block_size = 4096;
inline constexpr char rng[] = "Philox4x32-10/Box-Muller-v1";

bool has_openmp() noexcept;
const char* compiler() noexcept;
const char* floating_point_options() noexcept;
double analytical(Inputs inputs, Model model, Side side);
std::vector<double> analytical_batch(const Batch& batch, int threads);
Estimate simulate(Inputs inputs, Model model, Side side, MonteCarlo settings);

} // namespace valuation
} // namespace pricer
