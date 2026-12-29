#include <pricer/valuation/european.hpp>
#include <pricer/application/engine.hpp>

namespace pricer {
namespace {

template<class... Cases>
struct Overloaded : Cases... {
    using Cases::operator()...;
};

void check_threads(int threads) {
    if (threads < 1)
        throw InputError("threads must be positive");
    if (threads > 1 && !valuation::has_openmp())
        throw Unsupported("multiple threads require an OpenMP build");
}

double required(std::optional<double> field, const char* field_name) {
    if (!field)
        throw InputError(std::string(field_name) + " is required for this model");

    return *field;
}

valuation::Inputs resolve(const PriceRequest& request) {
    const auto& [option, market, model, method] = request;

    if (market.currency.size() != 3 ||
        market.currency.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZ") != std::string::npos)
        throw InputError("currency must be a three-letter uppercase code");

    const double years_to_expiry = market.years(option.maturity);
    if (option.settlement && market.years(*option.settlement) != years_to_expiry)
        throw Unsupported("only settlement at expiry is supported");

    const double underlying = model == Model::black_scholes
        ? required(market.spot, "spot")
        : required(market.forward, "forward");
    const double volatility = model == Model::bachelier
        ? required(market.normal_volatility, "normal_volatility")
        : required(market.volatility, "volatility");

    return {
        .strike = option.strike,
        .maturity = years_to_expiry,
        .underlying = underlying,
        .volatility = volatility,
        .rate = market.rate
    };
}

} // namespace

PricingEngine::PricingEngine(EngineConfig config) : config_(config) {
    check_threads(config_.threads);
}

PriceResult PricingEngine::price(const PriceRequest& request) const {
    using Clock = std::chrono::steady_clock;
    const auto start_time = Clock::now();
    const auto inputs = resolve(request);

    PriceResult result{
        .price = 0,
        .currency = request.market.currency,
        .snapshot_version = request.market.version,
        .model = request.model,
        .method = request.method,
        .standard_error = {},
        .confidence_interval = {},
        .execution_time = 0
    };

    const auto side = request.instrument.side;
    const auto simulate = [&](MonteCarlo& monte_carlo) {
        if (monte_carlo.threads == 0)
            monte_carlo.threads = config_.threads;
        check_threads(monte_carlo.threads);

        const auto [estimated_price, standard_error] =
            valuation::simulate(inputs, request.model, side, monte_carlo);

        if (!std::isfinite(standard_error))
            throw NumericalError("nonfinite Monte Carlo standard error");

        result.price = estimated_price;
        result.standard_error = standard_error;

        const double margin_of_error = 1.959963984540054 * standard_error;
        result.confidence_interval = std::pair{
            estimated_price - margin_of_error,
            estimated_price + margin_of_error
        };
    };

    std::visit(Overloaded{
        [&](const Analytical&) {
            result.price = valuation::analytical(inputs, request.model, side);
        },
        simulate
    }, result.method);

    if (!std::isfinite(result.price))
        throw NumericalError("nonfinite option price");

    result.execution_time = std::chrono::duration<double>(Clock::now() - start_time).count();
    return result;
}

std::vector<double> PricingEngine::price_batch(const Batch& batch) const {
    return valuation::analytical_batch(batch, config_.threads);
}

} // namespace pricer
