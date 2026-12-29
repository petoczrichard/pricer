#include <pricer/valuation/european.hpp>
#include <pricer/simulation/terminal.hpp>

#include <array>
#include <format>
#include <limits>
#include <numbers>

namespace pricer::valuation {
namespace {

double cdf(double standard_score) {
    return 0.5 * std::erfc(-standard_score * std::numbers::sqrt2 / 2.0);
}

template<Model PricingModel>
struct TerminalDistribution {
    double forward, deviation;

    double sample(double z) const noexcept {
        if constexpr (PricingModel == Model::bachelier)
            return forward + deviation * z;
        else
            return forward * std::exp(deviation * (z - 0.5 * deviation));
    }
};

double log_moneyness(double forward, double strike) {
    const double gap = forward - strike;
    if (std::abs(gap) < 0.01 * strike) return std::log1p(gap / strike);

    // Outside these bounds division may overflow or produce a subnormal ratio.
    if (strike < 1e-150 || strike > 1e150 ||
        forward < 1e-150 || forward > 1e150)
        return std::log(forward) - std::log(strike);

    return std::log(forward / strike);
}

double scaled_cdf(double scale, double x) {
    if (x >= -37) return scale * cdf(x);

    // Below -37 the CDF approaches the subnormal range. Use the Mills ratio
    // expansion in log space so the product can still be represented.
    if (x < -55) return 0; // Even DBL_MAX times this probability rounds to zero.

    const double t = 1 / (x * x);
    const double series = 1 - t * (1 - t * (3 - t * (15 - t * (105 - 945 * t))));

    return std::exp(std::log(scale) - 0.5 * x * x) * series /
           (-x * std::sqrt(2 * std::numbers::pi));
}

double black_value(double forward, double deviation, VanillaPayoff payoff) {
    const double strike = payoff.strike;
    if (forward == strike && deviation < std::numeric_limits<double>::min())
        return (forward * deviation) / std::sqrt(2 * std::numbers::pi);
    if (forward == strike)
        return forward * std::erf(deviation / (2 * std::numbers::sqrt2));

    const double d = log_moneyness(forward, strike) / deviation;
    if (deviation < 1e-4) {
        // Price the OTM side, then recover the ITM side by parity. Integrate
        // the normal density over the narrow CDF interval by midpoint expansion.
        const double x = std::abs(d);
        if (x > 55) return payoff(forward);

        const double width = std::min(forward, strike) * deviation;
        const double mass = (
            x > 37
                ? std::exp(std::log(width) - 0.5 * x * x)
                : width * std::exp(-0.5 * x * x)
        ) / std::sqrt(2 * std::numbers::pi);
        const double correction = (x * x - 1) * deviation * deviation / 24;
        const double time_value = mass * (1 + correction)
            - scaled_cdf(std::abs(forward - strike), -x - 0.5 * deviation);

        return payoff(forward) + time_value;
    }

    const double d1 = d + 0.5 * deviation;
    const double d2 = d - 0.5 * deviation;

    return payoff.sign * (scaled_cdf(forward, payoff.sign * d1) -
                          scaled_cdf(strike, payoff.sign * d2));
}

template<Model PricingModel>
struct Valuation {
    double discount;
    TerminalDistribution<PricingModel> distribution;
    VanillaPayoff payoff;

    Valuation(Inputs inputs, double sign)
        : discount(std::exp(-inputs.rate * inputs.maturity)),
          distribution{
              .forward = PricingModel == Model::black_scholes
                  ? inputs.underlying / discount
                  : inputs.underlying,
              .deviation = inputs.volatility * std::sqrt(inputs.maturity)
          },
          payoff{
              .strike = inputs.strike,
              .sign = sign
          } {}

    double intrinsic() const {
        return discount * payoff(distribution.forward);
    }

    double value() const {
        const auto [forward, deviation] = distribution;
        if (deviation == 0) return intrinsic();

        double price;
        if constexpr (PricingModel == Model::bachelier) {
            const double difference = payoff.sign * (forward - payoff.strike);
            const double score = difference / deviation;
            const double density =
                std::exp(-0.5 * score * score) / std::sqrt(2 * std::numbers::pi);
            price = difference * cdf(score) + deviation * density;
        } else {
            price = black_value(forward, deviation, payoff);
        }

        // Only clamp roundoff. Nonfinite results are reported outside parallel loops.
        constexpr double tolerance = 16 * std::numeric_limits<double>::epsilon();
        if (price < 0 &&
            -price > tolerance * std::max(std::abs(forward), std::abs(payoff.strike)))
            return std::numeric_limits<double>::quiet_NaN();

        return discount * std::max(price, 0.0);
    }

    double discounted_payoff(double z) const {
        return discount * payoff(distribution.sample(z));
    }
};

template<class Operation>
auto dispatch(Model model, Operation operation) {
    switch (model) {
        case Model::black_scholes:
            return operation.template operator()<Model::black_scholes>();
        case Model::black76:
            return operation.template operator()<Model::black76>();
        case Model::bachelier:
            return operation.template operator()<Model::bachelier>();
    }

    throw Unsupported("unsupported European pricing model");
}

double direction(Side side) {
    if (side == Side::call) return 1.0;
    if (side == Side::put) return -1.0;

    throw InputError("invalid option side");
}

[[noreturn]] void invalid(const char* message, double value) {
    throw InputError(std::format("{}, got {}", message, value));
}

template<Model PricingModel>
void validate(Inputs inputs) {
    if (!std::isfinite(inputs.maturity) || inputs.maturity < 0)
        invalid("maturity must be finite and nonnegative", inputs.maturity);
    if (!std::isfinite(inputs.rate))
        invalid("rate must be finite", inputs.rate);
    if (!std::isfinite(inputs.volatility) || inputs.volatility < 0)
        invalid("volatility must be finite and nonnegative", inputs.volatility);
    if (!std::isfinite(inputs.underlying))
        invalid("underlying must be finite", inputs.underlying);
    if (!std::isfinite(inputs.strike))
        invalid("strike must be finite", inputs.strike);

    if constexpr (PricingModel != Model::bachelier) {
        if (inputs.underlying <= 0)
            invalid("lognormal underlying must be positive", inputs.underlying);
        if (inputs.strike <= 0)
            invalid("lognormal strike must be positive", inputs.strike);
    }

    // Keep both discounting and its reciprocal below the double overflow limit.
    constexpr double max_abs_rate_time = 700;
    if (std::abs(inputs.rate * inputs.maturity) > max_abs_rate_time ||
        !std::isfinite(inputs.volatility * std::sqrt(inputs.maturity)))
        throw InputError(std::format(
            "rate {} or volatility {} out of range for maturity {}",
            inputs.rate,
            inputs.volatility,
            inputs.maturity
        ));

    if constexpr (PricingModel == Model::black_scholes) {
        // With |rate * maturity| <= 700 this range maps to normal doubles
        // even at both endpoints. Avoid a second exp for ordinary spots.
        if (inputs.underlying >= 1e-3 && inputs.underlying <= 1e4) return;

        const double forward = inputs.underlying / std::exp(-inputs.rate * inputs.maturity);
        if (!std::isfinite(forward) || forward == 0)
            throw InputError("implied forward out of range");
    }
}

Inputs row(const Batch& batch, std::size_t row_index) {
    return {
        .strike = batch.strikes[row_index],
        .maturity = batch.maturities[row_index],
        .underlying = batch.underlyings[row_index],
        .volatility = batch.volatilities[row_index],
        .rate = batch.rates[row_index]
    };
}

template<Model PricingModel>
Estimate run(Inputs inputs, double payoff_sign, MonteCarlo settings) {
    validate<PricingModel>(inputs);

    const auto observation_count = settings.paths / (settings.antithetic ? 2 : 1);
    if (observation_count < 2 || (settings.antithetic && settings.paths % 2))
        throw InputError("need at least two observations and complete antithetic pairs");

    const Valuation<PricingModel> valuation(inputs, payoff_sign);
    if (valuation.distribution.deviation == 0)
        return {
            .price = valuation.intrinsic(),
            .standard_error = 0.0
        };

    // Bound scratch space even for very large runs. Each block owns its reduction.
    constexpr int blocks_per_wave = 256;
    std::array<simulation::Moments, blocks_per_wave> block_moments;
    simulation::Moments overall_moments;
    const auto block_count = 1 + (observation_count - 1) / block_size;

    for (
        std::uint64_t wave_start = 0;
        wave_start < block_count;
        wave_start += blocks_per_wave
    ) {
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
                const double discounted_payoff = valuation.discounted_payoff(normal_draw);
                local_moments.add(settings.antithetic
                    ? 0.5 * discounted_payoff
                        + 0.5 * valuation.discounted_payoff(-normal_draw)
                    : discounted_payoff);
            };

            for (std::uint64_t offset = 0; offset < block_observations; offset += 2) {
                const auto [first_draw, second_draw] =
                    simulation::normals(settings.seed, (first_observation + offset) / 2);

                observe(first_draw);
                if (offset + 1 < block_observations)
                    observe(second_draw);
            }

            block_moments[block_offset] = local_moments;
        }

        for (int block_offset = 0; block_offset < wave_size; ++block_offset)
            overall_moments.merge(block_moments[block_offset]);
    }

    return {
        .price = overall_moments.mean,
        .standard_error = overall_moments.standard_error()
    };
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
        return Valuation<PricingModel>(inputs, payoff_sign).value();
    });
}

std::vector<double> analytical_batch(const Batch& batch, int threads) {
    const auto row_count = batch.strikes.size();
    if (batch.maturities.size() != row_count ||
        batch.underlyings.size() != row_count ||
        batch.volatilities.size() != row_count ||
        batch.rates.size() != row_count)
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
                    Valuation<PricingModel>(row(batch, row_index), payoff_sign).value();
        }

        for (std::size_t row_index = 0; row_index < row_count; ++row_index)
            if (!std::isfinite(prices[row_index]))
                throw NumericalError("nonfinite price at row " + std::to_string(row_index));

        return prices;
    });
}

Estimate simulate(
    Inputs inputs,
    Model model,
    Side side,
    MonteCarlo settings
) {
    const double payoff_sign = direction(side);

    return dispatch(model, [&]<Model PricingModel>() {
        return run<PricingModel>(inputs, payoff_sign, settings);
    });
}

} // namespace pricer::valuation
