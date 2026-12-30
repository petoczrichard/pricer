#pragma once

#include <pricer/valuation/types.hpp>
#include <pricer/numerics/root_finding.hpp>
#include <array>
#include <string>

namespace pricer {

enum class Measure { price, delta, gamma, vega, theta, rho, vanna, volga };
enum class Stencil { central, forward, backward };

enum class DifferenceScheme { central, richardson };
using SolverMethod = numerics::RootMethod;

using Measures = std::vector<Measure>;

template<class T>
using Columns = std::array<T, static_cast<std::size_t>(Measure::volga) + 1>;

constexpr std::size_t index_of(Measure measure) {
    return static_cast<std::size_t>(measure);
}

inline const char* risk_unit(Model model, Measure measure) {
    const bool spot = model == Model::black_scholes;
    switch (measure) {
        case Measure::price:
            return "currency per contract";
        case Measure::delta:
            return spot ? "PV per spot unit" : "PV per forward unit";
        case Measure::gamma:
            return spot ? "PV per squared spot unit" : "PV per squared forward unit";
        case Measure::vega:
            return model == Model::bachelier
                ? "PV per absolute volatility unit"
                : "PV per decimal volatility unit";
        case Measure::theta:
            return "PV per elapsed year";
        case Measure::rho:
            return "PV per decimal rate unit";
        case Measure::vanna:
            return model == Model::bachelier
                ? "forward delta per absolute volatility unit"
                : spot ? "spot delta per decimal volatility unit"
                       : "forward delta per decimal volatility unit";
        case Measure::volga:
            return model == Model::bachelier
                ? "PV per squared absolute volatility unit"
                : "PV per squared decimal volatility unit";
    }
    throw InputError("invalid measure");
}

struct FiniteDifference {
    double relative_step = 1e-4;
    double absolute_step = 1e-6;
    DifferenceScheme scheme = DifferenceScheme::central;
    bool adaptive = false;
};

struct Pathwise {
    MonteCarlo simulation;
};

struct PairedBump {
    MonteCarlo simulation;
    FiniteDifference bumps{};
};

struct LikelihoodRatio {
    MonteCarlo simulation;
};

struct ExperimentalAD {};

using RiskMethod = std::variant<
    Analytical,
    FiniteDifference,
    Pathwise,
    PairedBump,
    LikelihoodRatio,
    ExperimentalAD
>;

struct RiskRequest {
    EuropeanOption instrument;
    MarketSnapshot market;
    Model model;
    RiskMethod method = Analytical{};
    Measures requested = {}; // Empty selects all supported measures.
};

struct DifferenceInfo {
    double step;
    Stencil stencil;
    std::optional<double> volatility_step;
    std::optional<Stencil> volatility_stencil;
    bool extrapolated = false;
};

// Raw derivatives in supplied underlying, volatility and rate units.
// Theta is annual calendar decay with other quoted inputs held fixed.
struct RiskResult {
    std::string currency;
    std::uint64_t snapshot_version;
    Model model;
    RiskMethod method;
    Columns<bool> requested{};
    Columns<std::optional<double>> values{};
    Columns<std::optional<double>> standard_errors{};
    Columns<std::optional<DifferenceInfo>> differences{};
    Columns<std::optional<double>> control_coefficients{};
    std::uint64_t observations = 0;
    bool right_hand_vega = false;

    std::optional<double> operator[](Measure measure) const {
        return values.at(index_of(measure));
    }
};

struct BatchRisk {
    Model model;
    Columns<bool> requested{};
    Columns<std::vector<double>> values;
    Columns<std::vector<std::uint8_t>> available;
};

struct SolverSettings {
    double initial_guess = 0.2;
    double max_volatility = 1e6;
    double price_tolerance = 1e-12;
    double volatility_tolerance = 1e-12;
    int max_iterations = 100;
    int max_evaluations = 160;
    SolverMethod method = SolverMethod::safeguarded_newton;
};

struct ImpliedVolatilityBatch {
    std::span<const double> strikes;
    std::span<const double> maturities;
    std::span<const double> underlyings;
    std::span<const double> rates;
    std::span<const double> target_prices;
    Model model;
    Side side = Side::call;
    SolverSettings solver{};
};

struct ImpliedVolatilityRequest {
    EuropeanOption instrument;
    MarketSnapshot market;
    Model model;
    double target_price;
    SolverSettings solver{};
};

enum class SolverStatus {
    converged,
    zero_volatility,
    below_bound,
    above_bound,
    no_finite_root,
    unidentifiable,
    bracket_exhausted,
    iteration_limit,
    evaluation_limit,
    nonfinite,
    stagnation
};

struct SolverResult {
    SolverStatus status;
    std::optional<double> volatility;
    std::optional<double> residual;
    std::optional<double> bracket_width;
    int iterations = 0;
    int function_evaluations = 0;
    bool poorly_conditioned = false;
};

} // namespace pricer
