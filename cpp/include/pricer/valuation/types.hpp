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
    std::uint64_t control_pilot_paths = 0; // Additional independent paths, zero disables.
};

struct Batch {
    // ACT/365F years, spot for Black-Scholes or forward otherwise.
    // Bachelier takes absolute volatility, lognormal models take decimals.
    std::span<const double> strikes,
                            maturities,
                            underlyings,
                            volatilities,
                            rates;
    Model model;
    Side side = Side::call;
};

} // namespace pricer
