#include <pricer/valuation/european.hpp>
#include <pricer/simulation/terminal.hpp>

#include <array>
#include <numbers>

namespace pricer::valuation {
namespace {

double cdf(double standard_score) {
    return 0.5 * std::erfc(-standard_score * std::numbers::sqrt2 / 2.0);
}

template<Model PricingModel>
struct Distribution {
    double discount_factor, forward, strike, deviation;

    explicit Distribution(Inputs inputs)
        : discount_factor(std::exp(-inputs.rate * inputs.maturity)),
          forward(PricingModel == Model::black_scholes
                      ? inputs.underlying / discount_factor : inputs.underlying),
          strike(inputs.strike), deviation(inputs.volatility * std::sqrt(inputs.maturity)) {}

    double intrinsic(double payoff_sign) const {
        return discount_factor * std::max(payoff_sign * (forward - strike), 0.0);
    }

    double value(double payoff_sign) const {
        if (deviation == 0) return intrinsic(payoff_sign);
        const double difference = payoff_sign * (forward - strike);
        if constexpr (PricingModel == Model::bachelier) {
            const double standard_score = difference / deviation;
            const double normal_density = std::exp(-0.5 * standard_score * standard_score) /
                                          std::sqrt(2.0 * std::numbers::pi);
            return discount_factor * std::max(
                difference * cdf(standard_score) + deviation * normal_density, 0.0);
        } else {
            const double scaled_log_moneyness = std::log(forward / strike) / deviation;
            const double d1 = scaled_log_moneyness + 0.5 * deviation;
            const double d2 = scaled_log_moneyness - 0.5 * deviation;
            const double undiscounted_price = payoff_sign *
                (forward * cdf(payoff_sign * d1) - strike * cdf(payoff_sign * d2));
            return discount_factor * std::max(undiscounted_price, 0.0);
        }
    }

    double sample(double normal_draw, double payoff_sign) const {
        double terminal_price;
        if constexpr (PricingModel == Model::bachelier)
            terminal_price = forward + deviation * normal_draw;
        else
            terminal_price = forward * std::exp(deviation * (normal_draw - 0.5 * deviation));
        return discount_factor * std::max(payoff_sign * (terminal_price - strike), 0.0);
    }
};

template<class Operation>
auto dispatch(Model model, Operation operation) {
    switch (model) {
        case Model::black_scholes: return operation.template operator()<Model::black_scholes>();
        case Model::black76: return operation.template operator()<Model::black76>();
        case Model::bachelier: return operation.template operator()<Model::bachelier>();
    }
    throw Unsupported("unsupported European pricing model");
}

double direction(Side side) {
    if (side == Side::call) return 1.0;
    if (side == Side::put) return -1.0;
    throw InputError("invalid option side");
}

template<Model PricingModel>
void validate(Inputs inputs) {
    if (!std::isfinite(inputs.maturity) || inputs.maturity < 0)
        throw InputError("maturity must be finite and nonnegative");
    if (!std::isfinite(inputs.rate)) throw InputError("rate must be finite");
    if (!std::isfinite(inputs.volatility) || inputs.volatility < 0)
        throw InputError("volatility must be finite and nonnegative");
    if (!std::isfinite(inputs.underlying)) throw InputError("underlying must be finite");
    if (!std::isfinite(inputs.strike)) throw InputError("strike must be finite");
    if constexpr (PricingModel != Model::bachelier) {
        if (inputs.underlying <= 0) throw InputError("lognormal underlying must be positive");
        if (inputs.strike <= 0) throw InputError("lognormal strike must be positive");
    }
    if (std::abs(inputs.rate * inputs.maturity) > 700 ||
        !std::isfinite(inputs.volatility * std::sqrt(inputs.maturity)))
        throw InputError("rate or volatility out of range for maturity");
    if constexpr (PricingModel == Model::black_scholes) {
        const double forward = inputs.underlying / std::exp(-inputs.rate * inputs.maturity);
        if (!std::isfinite(forward) || forward == 0)
            throw InputError("implied forward out of range");
    }
}

Inputs row(const Batch& batch, std::size_t row_index) {
    return {batch.strikes[row_index], batch.maturities[row_index], batch.underlyings[row_index],
            batch.volatilities[row_index], batch.rates[row_index]};
}

template<Model PricingModel>
Estimate run(Inputs inputs, double payoff_sign, MonteCarlo settings) {
    validate<PricingModel>(inputs);
    const auto observation_count = settings.paths / (settings.antithetic ? 2 : 1);
    if (observation_count < 2 || (settings.antithetic && settings.paths % 2))
        throw InputError("need at least two observations and complete antithetic pairs");
    const Distribution<PricingModel> distribution(inputs);
    if (distribution.deviation == 0) return {distribution.intrinsic(payoff_sign), 0.0};

    // Bound scratch space even for very large runs. Each block owns its reduction.
    constexpr int blocks_per_wave = 256;
    std::array<simulation::Moments, blocks_per_wave> block_moments;
    simulation::Moments overall_moments;
    const auto block_count = 1 + (observation_count - 1) / block_size;
    for (std::uint64_t wave_start = 0; wave_start < block_count; wave_start += blocks_per_wave) {
        const int wave_size = static_cast<int>(
            std::min<std::uint64_t>(blocks_per_wave, block_count - wave_start));
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(settings.threads) if(settings.threads > 1 && wave_size > 1)
#endif
        for (int block_offset = 0; block_offset < wave_size; ++block_offset) {
            const auto first_observation = (wave_start + block_offset) * block_size;
            const auto block_observations =
                std::min<std::uint64_t>(block_size, observation_count - first_observation);
            simulation::Moments local_moments;
            const auto observe = [&](double normal_draw) {
                const double discounted_payoff = distribution.sample(normal_draw, payoff_sign);
                local_moments.add(settings.antithetic
                    ? 0.5 * discounted_payoff + 0.5 * distribution.sample(-normal_draw, payoff_sign)
                    : discounted_payoff);
            };
            for (std::uint64_t offset = 0; offset < block_observations; offset += 2) {
                const auto [first_draw, second_draw] =
                    simulation::normals(settings.seed, (first_observation + offset) / 2);
                observe(first_draw);
                if (offset + 1 < block_observations) observe(second_draw);
            }
            block_moments[block_offset] = local_moments;
        }
        for (int block_offset = 0; block_offset < wave_size; ++block_offset)
            overall_moments.merge(block_moments[block_offset]);
    }
    return {overall_moments.mean, overall_moments.standard_error()};
}

} // namespace

const char* compiler() noexcept {
    return PRICER_COMPILER;
}

const char* floating_point_options() noexcept {
#if defined(_MSC_VER)
    return "/fp:precise";
#elif defined(__GNUC__) || defined(__clang__)
    return "-fno-fast-math -ffp-contract=off";
#else
    return "compiler defaults";
#endif
}

bool has_openmp() noexcept {
#ifdef _OPENMP
    return true;
#else
    return false;
#endif
}

double analytical(Inputs inputs, Model model, Side side) {
    const double payoff_sign = direction(side);
    return dispatch(model, [&]<Model PricingModel>() {
        validate<PricingModel>(inputs);
        return Distribution<PricingModel>(inputs).value(payoff_sign);
    });
}

std::vector<double> analytical_batch(const Batch& batch, int threads) {
    const auto row_count = batch.strikes.size();
    if (batch.maturities.size() != row_count || batch.underlyings.size() != row_count ||
        batch.volatilities.size() != row_count || batch.rates.size() != row_count)
        throw InputError("batch arrays must have equal lengths");
    const double payoff_sign = direction(batch.side);
    return dispatch(batch.model, [&]<Model PricingModel>() {
        for (std::size_t row_index = 0; row_index < row_count; ++row_index) {
            try {
                validate<PricingModel>(row(batch, row_index));
            } catch (const InputError& error) {
                throw InputError("row " + std::to_string(row_index) + ": " + error.what());
            }
        }
        std::vector<double> prices(row_count);
        const auto block_count = static_cast<std::ptrdiff_t>(
            row_count / block_size + (row_count % block_size != 0));
#ifdef _OPENMP
        // Make the capture explicit in C++ code for MSVC's OpenMP parser.
        const int thread_count = threads;
#pragma omp parallel for schedule(static) num_threads(thread_count) if(thread_count > 1 && block_count > 1)
#endif
        for (std::ptrdiff_t block_index = 0; block_index < block_count; ++block_index) {
            const auto first_row = block_index * block_size;
            const auto end_row = std::min(row_count, first_row + block_size);
#if defined(_OPENMP) && _OPENMP >= 201307
#pragma omp simd
#endif
            for (std::size_t row_index = first_row; row_index < end_row; ++row_index)
                prices[row_index] =
                    Distribution<PricingModel>(row(batch, row_index)).value(payoff_sign);
        }
        for (std::size_t row_index = 0; row_index < row_count; ++row_index)
            if (!std::isfinite(prices[row_index]))
                throw NumericalError("nonfinite price at row " + std::to_string(row_index));
        return prices;
    });
}

Estimate simulate(Inputs inputs, Model model, Side side, MonteCarlo settings) {
    const double payoff_sign = direction(side);
    return dispatch(model, [&]<Model PricingModel>() {
        return run<PricingModel>(inputs, payoff_sign, settings);
    });
}

} // namespace pricer::valuation
