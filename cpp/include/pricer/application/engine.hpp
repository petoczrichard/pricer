#pragma once

#include <pricer/valuation/european.hpp>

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
private:
    EngineConfig config_;
};

inline PricingEngine make_engine(EngineConfig config = {}) {
    return PricingEngine(config);
}

} // namespace pricer
