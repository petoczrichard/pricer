#include <pricer/valuation/european.hpp>
#include <pricer/simulation/terminal.hpp>

#include <array>
#include <numbers>

namespace pricer::valuation {
namespace {

double cdf(double x) {
    return 0.5 * std::erfc(-x * std::numbers::sqrt2 / 2.0);
}

template<Model M>
struct Distribution {
    double discount, forward, strike, deviation;

    explicit Distribution(Inputs x)
        : discount(std::exp(-x.rate * x.maturity)),
          forward(M == Model::black_scholes ? x.underlying / discount : x.underlying),
          strike(x.strike), deviation(x.volatility * std::sqrt(x.maturity)) {}

    double intrinsic(double sign) const {
        return discount * std::max(sign * (forward - strike), 0.0);
    }

    double value(double sign) const {
        if (deviation == 0) return intrinsic(sign);
        const double difference = sign * (forward - strike);
        if constexpr (M == Model::bachelier) {
            const double d = difference / deviation;
            const double density = std::exp(-0.5 * d * d) /
                                   std::sqrt(2.0 * std::numbers::pi);
            return discount * std::max(difference * cdf(d) + deviation * density, 0.0);
        } else {
            const double z = std::log(forward / strike) / deviation;
            const double d1 = z + 0.5 * deviation;
            const double d2 = z - 0.5 * deviation;
            const double value = sign * (forward * cdf(sign * d1) - strike * cdf(sign * d2));
            return discount * std::max(value, 0.0);
        }
    }

    double sample(double z, double sign) const {
        double terminal;
        if constexpr (M == Model::bachelier)
            terminal = forward + deviation * z;
        else
            terminal = forward * std::exp(deviation * (z - 0.5 * deviation));
        return discount * std::max(sign * (terminal - strike), 0.0);
    }
};

template<class F>
auto dispatch(Model model, F f) {
    switch (model) {
        case Model::black_scholes: return f.template operator()<Model::black_scholes>();
        case Model::black76: return f.template operator()<Model::black76>();
        case Model::bachelier: return f.template operator()<Model::bachelier>();
    }
    throw Unsupported("unsupported European pricing model");
}

double direction(Side side) {
    if (side == Side::call) return 1.0;
    if (side == Side::put) return -1.0;
    throw InputError("invalid option side");
}

template<Model M>
void validate(Inputs x) {
    if (!std::isfinite(x.maturity) || x.maturity < 0)
        throw InputError("maturity must be finite and nonnegative");
    if (!std::isfinite(x.rate)) throw InputError("rate must be finite");
    if (!std::isfinite(x.volatility) || x.volatility < 0)
        throw InputError("volatility must be finite and nonnegative");
    if (!std::isfinite(x.underlying)) throw InputError("underlying must be finite");
    if (!std::isfinite(x.strike)) throw InputError("strike must be finite");
    if constexpr (M != Model::bachelier) {
        if (x.underlying <= 0) throw InputError("lognormal underlying must be positive");
        if (x.strike <= 0) throw InputError("lognormal strike must be positive");
    }
    if (std::abs(x.rate * x.maturity) > 700 ||
        !std::isfinite(x.volatility * std::sqrt(x.maturity)))
        throw InputError("rate or volatility out of range for maturity");
    if constexpr (M == Model::black_scholes) {
        const double forward = x.underlying / std::exp(-x.rate * x.maturity);
        if (!std::isfinite(forward) || forward == 0)
            throw InputError("implied forward out of range");
    }
}

Inputs row(const Batch& b, std::size_t i) {
    return {b.strikes[i], b.maturities[i], b.underlyings[i], b.volatilities[i], b.rates[i]};
}

template<Model M>
Estimate run(Inputs x, double sign, MonteCarlo mc) {
    validate<M>(x);
    const auto n = mc.paths / (mc.antithetic ? 2 : 1);
    if (n < 2 || (mc.antithetic && mc.paths % 2))
        throw InputError("need at least two observations and complete antithetic pairs");
    const Distribution<M> dist(x);
    if (dist.deviation == 0) return {dist.intrinsic(sign), 0.0};

    // Bound scratch space even for very large runs. Each block owns its reduction.
    constexpr int wave = 256;
    std::array<simulation::Moments, wave> partial;
    simulation::Moments total;
    const auto blocks = 1 + (n - 1) / block_size;
    for (std::uint64_t base = 0; base < blocks; base += wave) {
        const int size = static_cast<int>(std::min<std::uint64_t>(wave, blocks - base));
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(mc.threads) if(mc.threads > 1 && size > 1)
#endif
        for (int b = 0; b < size; ++b) {
            const auto first = (base + b) * block_size;
            const auto count = std::min<std::uint64_t>(block_size, n - first);
            simulation::Moments local;
            const auto observe = [&](double z) {
                const double pv = dist.sample(z, sign);
                local.add(mc.antithetic ? 0.5 * pv + 0.5 * dist.sample(-z, sign) : pv);
            };
            for (std::uint64_t j = 0; j < count; j += 2) {
                const auto [z0, z1] = simulation::normals(mc.seed, (first + j) / 2);
                observe(z0);
                if (j + 1 < count) observe(z1);
            }
            partial[b] = local;
        }
        for (int b = 0; b < size; ++b) total.merge(partial[b]);
    }
    return {total.mean, total.standard_error()};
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

double analytical(Inputs x, Model model, Side side) {
    const double sign = direction(side);
    return dispatch(model, [&]<Model M>() {
        validate<M>(x);
        return Distribution<M>(x).value(sign);
    });
}

std::vector<double> analytical_batch(const Batch& batch, int threads) {
    const auto n = batch.strikes.size();
    if (batch.maturities.size() != n || batch.underlyings.size() != n ||
        batch.volatilities.size() != n || batch.rates.size() != n)
        throw InputError("batch arrays must have equal lengths");
    const double sign = direction(batch.side);
    return dispatch(batch.model, [&]<Model M>() {
        for (std::size_t i = 0; i < n; ++i) {
            try {
                validate<M>(row(batch, i));
            } catch (const InputError& e) {
                throw InputError("row " + std::to_string(i) + ": " + e.what());
            }
        }
        std::vector<double> prices(n);
        const auto blocks = static_cast<std::ptrdiff_t>(n / block_size + (n % block_size != 0));
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads) if(threads > 1 && blocks > 1)
#endif
        for (std::ptrdiff_t b = 0; b < blocks; ++b) {
            const auto first = b * block_size;
            const auto end = std::min(n, first + block_size);
#if defined(_OPENMP) && _OPENMP >= 201307
#pragma omp simd
#endif
            for (std::size_t i = first; i < end; ++i)
                prices[i] = Distribution<M>(row(batch, i)).value(sign);
        }
        for (std::size_t i = 0; i < n; ++i)
            if (!std::isfinite(prices[i]))
                throw NumericalError("nonfinite price at row " + std::to_string(i));
        return prices;
    });
}

Estimate simulate(Inputs x, Model model, Side side, MonteCarlo settings) {
    const double sign = direction(side);
    return dispatch(model, [&]<Model M>() { return run<M>(x, sign, settings); });
}

} // namespace pricer::valuation
