#include <pricer/application/engine.hpp>

namespace pricer {
namespace {

void check_threads(int threads) {
    if (threads < 1) throw InputError("threads must be positive");
    if (threads > 1 && !valuation::has_openmp())
        throw Unsupported("multiple threads require an OpenMP build");
}

double required(std::optional<double> field, const char* name) {
    if (!field) throw InputError(std::string(name) + " is required for this model");
    return *field;
}

valuation::Inputs resolve(const PriceRequest& request) {
    const auto& [option, market, model, method] = request;
    if (market.currency.size() != 3 ||
        market.currency.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZ") != std::string::npos)
        throw InputError("currency must be a three-letter uppercase code");
    const double t = market.years(option.maturity);
    if (option.settlement && market.years(*option.settlement) != t)
        throw Unsupported("only settlement at expiry is supported");
    const double underlying = model == Model::black_scholes
        ? required(market.spot, "spot") : required(market.forward, "forward");
    const double vol = model == Model::bachelier
        ? required(market.normal_volatility, "normal_volatility")
        : required(market.volatility, "volatility");
    return {option.strike, t, underlying, vol, market.rate};
}

} // namespace

PricingEngine::PricingEngine(EngineConfig config) : config_(config) {
    check_threads(config_.threads);
}

PriceResult PricingEngine::price(const PriceRequest& request) const {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    const auto x = resolve(request);
    PriceResult result{0, request.market.currency, request.market.version,
                       request.model, request.method, {}, {}, 0};
    const auto side = request.instrument.side;
    if (auto* mc = std::get_if<MonteCarlo>(&result.method)) {
        if (mc->threads == 0) mc->threads = config_.threads;
        check_threads(mc->threads);
        const auto [pv, se] = valuation::simulate(x, request.model, side, *mc);
        if (!std::isfinite(se)) throw NumericalError("nonfinite Monte Carlo standard error");
        result.price = pv;
        result.standard_error = se;
        const double half_width = 1.959963984540054 * se;
        result.confidence_interval = std::pair{pv - half_width, pv + half_width};
    } else {
        result.price = valuation::analytical(x, request.model, side);
    }
    if (!std::isfinite(result.price)) throw NumericalError("nonfinite option price");
    result.execution_time = std::chrono::duration<double>(Clock::now() - start).count();
    return result;
}

std::vector<double> PricingEngine::price_batch(const Batch& batch) const {
    return valuation::analytical_batch(batch, config_.threads);
}

} // namespace pricer
