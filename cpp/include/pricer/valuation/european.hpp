#pragma once

#include <pricer/risk/types.hpp>

namespace pricer {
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

void risk(
    Inputs inputs,
    Side side,
    const Measures& requested,
    RiskResult& result
);
BatchRisk risk_batch(
    const Batch& batch,
    const Measures& requested,
    int threads
);
std::vector<SolverResult> invert_batch(
    const ImpliedVolatilityBatch& batch,
    int threads
);
SolverResult invert(
    Inputs inputs,
    Model model,
    Side side,
    double target,
    SolverSettings settings
);

double analytical(Inputs inputs, Model model, Side side);
std::vector<double> analytical_batch(const Batch& batch, int threads);
Estimate simulate(
    Inputs inputs,
    Model model,
    Side side,
    MonteCarlo settings
);

} // namespace valuation
} // namespace pricer
