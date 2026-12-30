#pragma once

#include <pricer/risk/types.hpp>

namespace pricer {

using Method = std::variant<Analytical, MonteCarlo>;

struct PriceRequest {
    EuropeanOption instrument;
    MarketSnapshot market;
    Model model;
    Method method = Analytical{};
};

struct PriceResult {
    double price;
    std::string currency;
    std::uint64_t snapshot_version;
    Model model;
    Method method;
    std::optional<double> standard_error;
    std::optional<std::pair<double, double>> confidence_interval; // approximate 95%
    double execution_time; // seconds
};

struct EngineConfig {
    int threads = 1;
};

class PricingEngine {
public:
    explicit PricingEngine(EngineConfig config = {});
    [[nodiscard]] PriceResult price(const PriceRequest& request) const;
    [[nodiscard]] std::vector<double> price_batch(const Batch& batch) const;

    [[nodiscard]] RiskResult greeks(const RiskRequest& request) const;
    [[nodiscard]] BatchRisk greeks_batch(
        const Batch& batch,
        const Measures& requested = {}
    ) const;
    [[nodiscard]] SolverResult implied_volatility(
        const ImpliedVolatilityRequest& request
    ) const;

    [[nodiscard]] std::vector<SolverResult> implied_volatility_batch(
        const ImpliedVolatilityBatch& batch
    ) const;

private:
    EngineConfig config_;
};

inline PricingEngine make_engine(EngineConfig config = {}) {
    return PricingEngine(config);
}

} // namespace pricer
