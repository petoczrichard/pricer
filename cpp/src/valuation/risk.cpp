#include "terminal_detail.hpp"
#include "experimental_ad.hpp"
#include <pricer/numerics/differentiation.hpp>

namespace pricer::valuation {
namespace {
using namespace detail;

constexpr auto pv = index_of(Measure::price);
constexpr auto delta = index_of(Measure::delta);
constexpr auto gamma = index_of(Measure::gamma);
constexpr auto vega = index_of(Measure::vega);
constexpr auto theta = index_of(Measure::theta);
constexpr auto rho = index_of(Measure::rho);
constexpr auto vanna = index_of(Measure::vanna);
constexpr auto volga = index_of(Measure::volga);
constexpr double missing = std::numeric_limits<double>::quiet_NaN();

Columns<bool> selection(const Measures& requested, const RiskMethod& method) {
    Columns<bool> selected{};
    selected.fill(requested.empty());

    for (auto measure : requested) {
        const auto i = index_of(measure);
        if (i >= selected.size()) throw InputError("invalid risk measure");
        selected[i] = true;
    }

    const bool pathwise = std::holds_alternative<Pathwise>(method);
    const bool simulation = pathwise || std::holds_alternative<PairedBump>(method)
        || std::holds_alternative<LikelihoodRatio>(method);
    const bool ad = std::holds_alternative<ExperimentalAD>(method);
    for (std::size_t i = delta; i <= volga; ++i) {
        const bool unsupported = (simulation && i > vega) ||
            (i == gamma && (pathwise || ad)) || (ad && i >= vanna);
        if (!unsupported) continue;
        if (selected[i] && !requested.empty())
            throw Unsupported("requested measure unavailable for this risk method");
        selected[i] = false;
    }
    return selected;
}

template<Model M>
Columns<double> sensitivities(Inputs inputs, double sign) {
    constexpr bool spot = M == Model::black_scholes;
    constexpr bool normal = M == Model::bachelier;
    const Valuation<M> option(inputs, sign);
    const auto [forward, deviation] = option.distribution;
    const double discount = option.discount;
    const double scale = spot ? 1.0 : discount;
    const double time = inputs.maturity;
    Scores scores{};
    Columns<double> values{};
    values[pv] = option.value(&scores);

    // A positive sigma can underflow when multiplied by sqrt(time).
    // The limiting ATM delta is half the signed slope in that case.
    const bool atm = forward == inputs.strike;
    const bool kink = atm && (time == 0 || inputs.volatility == 0);
    if (deviation == 0) {
        const bool exercised = sign * (forward - inputs.strike) > 0;
        scores.probability = atm ? 0.5 : static_cast<double>(exercised);
        scores.d1 = 0;
    }

    const double density = deviation == 0 && !atm ? 0 : scores.density();
    values[delta] = kink ? missing : sign * scale * scores.probability;
    values[gamma] = atm && deviation == 0 ? missing : 0;
    if (deviation > 0)
        values[gamma] = scale * density / deviation / (normal ? 1.0 : inputs.underlying);

    const double weight = normal ? discount : scale * inputs.underlying;
    values[vega] = weight * density * std::sqrt(time);
    if (kink) values[vanna] = missing;
    if (deviation > 0 && density > 0) {
        const double d2 = normal ? scores.d1 : scores.d2;
        values[vanna] = -scale * density * d2 / inputs.volatility;
        values[volga] = values[vega] * scores.d1 * d2 / inputs.volatility;
    }

    if (time == 0) {
        values[theta] = missing;
        return values;
    }

    // Carry is the derivative with respect to r*T at fixed total deviation.
    double carry = -values[pv];
    if constexpr (spot) {
        const double probability = deviation == 0
            ? scores.probability
            : cdf(sign * scores.d2);
        carry = sign * (discount * probability) * inputs.strike;
    }

    values[rho] = spot && kink ? missing : time * carry;
    const double diffusion = 0.5 * (weight * density)
        * (inputs.volatility / std::sqrt(time));
    values[theta] = spot && kink && inputs.rate != 0
        ? missing
        : -inputs.rate * carry - diffusion;
    return values;
}

double step_size(double x, FiniteDifference bumps) {
    if (!std::isfinite(bumps.relative_step) || bumps.relative_step < 0 ||
        !std::isfinite(bumps.absolute_step) || bumps.absolute_step < 0)
        throw InputError("steps must be finite and nonnegative");

    const double h = std::max(bumps.absolute_step, bumps.relative_step * std::abs(x));
    if (!std::isfinite(h) || x + h == x || x - h == x)
        throw InputError("bump is not representable");

    return h;
}

struct Axis {
    double Inputs::* field;
    double step;
    int direction;

    Stencil stencil() const {
        if (direction == 0) return Stencil::central;
        return direction > 0 ? Stencil::forward : Stencil::backward;
    }
};

template<Model M>
void differences(
    Inputs inputs,
    double sign,
    FiniteDifference bumps,
    const Columns<double>& base,
    RiskResult& result
) {
    const auto forward = Valuation<M>(inputs, sign).distribution.forward;
    if (bumps.scheme != DifferenceScheme::central &&
        bumps.scheme != DifferenceScheme::richardson)
        throw InputError("invalid difference scheme");

    const bool extrapolate = bumps.scheme == DifferenceScheme::richardson;
    for (std::size_t i = delta; i <= volga; ++i) {
        if (!result.requested[i] || !std::isfinite(base[i])) continue;
        const bool second = i == gamma || i == volga;
        const auto axis = [&](double Inputs::* field) -> std::optional<Axis> {
            const double x = inputs.*field;
            double h = step_size(x, bumps);
            if (bumps.adaptive) {
                // Start above the usual cancellation scale, then halve and
                // retain the most stable pair of successive estimates.
                const double order = second || i == vanna ? 4.0 : 3.0;
                const double scale = std::max(std::abs(x), 1.0);
                h = std::max(h, 8 * scale * std::pow(
                    std::numeric_limits<double>::epsilon(),
                    1 / order
                ));
                if (field == &Inputs::volatility || field == &Inputs::maturity ||
                    (field == &Inputs::underlying && M != Model::bachelier)) {
                    if (x > 0) h = std::min(h, 0.25 * x);
                }
            }

            const auto valid = [&](double offset) {
                auto shifted = inputs;
                shifted.*field += offset;
                try {
                    validate<M>(shifted);
                } catch (const InputError&) {
                    return false;
                }

                if (inputs.volatility == 0 || inputs.maturity == 0) {
                    const auto bumped = Valuation<M>(shifted, sign).distribution.forward;
                    if ((forward < inputs.strike && bumped > inputs.strike) ||
                        (forward > inputs.strike && bumped < inputs.strike))
                        return false;
                }
                return true;
            };

            const int direction = !valid(-h) ? 1 : !valid(h) ? -1 : 0;
            if (direction && (!valid(direction * h) || !valid(direction * 2 * h) ||
                (second && !valid(direction * 3 * h))))
                return std::nullopt;

            return Axis{
                .field = field,
                .step = h,
                .direction = direction
            };
        };

        auto field = &Inputs::underlying;
        if (i == vega || i == volga) field = &Inputs::volatility;
        if (i == theta) field = &Inputs::maturity;
        if (i == rho) field = &Inputs::rate;
        const auto primary = axis(field);
        if (!primary) continue;
        const auto mixed = i == vanna ? axis(&Inputs::volatility) : std::nullopt;
        if (i == vanna && !mixed) continue;

        const auto estimate = [&](double factor) {
            const auto along_primary = [&](double volatility_offset) {
                auto shifted = inputs;
                shifted.volatility += volatility_offset;
                const auto price = [&](double offset) {
                    auto point = shifted;
                    point.*field += offset;
                    return Valuation<M>(point, sign).value();
                };
                return numerics::difference(
                    price,
                    volatility_offset == 0 ? base[pv] : price(0),
                    primary->step * factor,
                    primary->direction,
                    second
                );
            };

            if (!mixed) return along_primary(0);
            return numerics::difference(
                along_primary,
                mixed->direction ? along_primary(0) : 0,
                mixed->step * factor,
                mixed->direction,
                false
            );
        };

        const auto representable = [&](const Axis& a, double factor) {
            const double x = inputs.*(a.field);
            const double step = a.step * factor;
            return x + step != x && x - step != x;
        };

        double previous = missing;
        double best_error = std::numeric_limits<double>::infinity();
        const int levels = bumps.adaptive ? 9 : extrapolate ? 2 : 1;
        for (int level = 0; level < levels; ++level) {
            const double factor = std::ldexp(1.0, -level);
            if (!representable(*primary, factor) || (mixed && !representable(*mixed, factor))) {
                if (!result.differences[i]) throw InputError("refined bump rounded away");
                break;
            }

            const double fine = estimate(factor);
            if ((extrapolate || bumps.adaptive) && !std::isfinite(previous)) {
                previous = fine;
                continue;
            }

            const double error = bumps.adaptive ? std::abs(fine - previous) : 0;
            const double value = extrapolate ? fine + (fine - previous) / 3 : fine;
            previous = fine;
            if (!std::isfinite(value) || error >= best_error) continue;

            best_error = error;
            result.values[i] = i == theta ? -value : value;
            result.differences[i] = DifferenceInfo{
                .step = primary->step * factor,
                .stencil = primary->stencil(),
                .extrapolated = extrapolate
            };
            if (mixed) {
                result.differences[i]->volatility_step = mixed->step * factor;
                result.differences[i]->volatility_stencil = mixed->stencil();
            }
        }
    }
}

template<class Statistic>
struct RiskMoments {
    std::array<Statistic, vega + 1> columns;

    void merge(const RiskMoments& other) {
        for (std::size_t i = pv; i <= vega; ++i)
            columns[i].merge(other.columns[i]);
    }
};

template<Model M>
void simulate_risk(
    Inputs inputs,
    double sign,
    MonteCarlo settings,
    const FiniteDifference* bumps,
    RiskResult& result
) {
    constexpr bool normal = M == Model::bachelier;
    const Valuation<M> option(inputs, sign);
    const auto [forward, width] = option.distribution;
    if (width == 0)
        throw Unsupported("simulated risk requires positive time and volatility");
    if (bumps && (bumps->adaptive || bumps->scheme != DifferenceScheme::central))
        throw Unsupported("paired simulation requires fixed central bumps");

    const bool likelihood = std::holds_alternative<LikelihoodRatio>(result.method);
    result.observations = observations(settings);
    const auto shifted = [&](bool underlying, int direction) {
        auto shifted_inputs = inputs;
        const bool needed = underlying
            ? result.requested[delta] || result.requested[gamma]
            : result.requested[vega];
        if (bumps && needed) {
            double& x = underlying ? shifted_inputs.underlying : shifted_inputs.volatility;
            const double step = step_size(x, *bumps);
            x += direction * step;
            validate<M>(shifted_inputs);
            const DifferenceInfo info{
                .step = step,
                .stencil = Stencil::central
            };
            if (underlying) {
                if (result.requested[delta]) result.differences[delta] = info;
                if (result.requested[gamma]) result.differences[gamma] = info;
            } else {
                result.differences[vega] = info;
            }
        }
        return Valuation<M>(shifted_inputs, sign);
    };

    const auto up = shifted(true, 1);
    const auto down = shifted(true, -1);
    const auto wider = shifted(false, 1);
    const auto narrower = shifted(false, -1);
    const double root_time = std::sqrt(inputs.maturity);

    struct Sample {
        std::array<double, vega + 1> values{};
        double control = 0;
    };

    const auto sample = [&](double z) {
        const double terminal = option.distribution.sample(z);
        Sample observation{};
        auto& value = observation.values;
        value[pv] = option.discount * option.payoff(terminal);
        if (settings.control_pilot_paths) {
            // Normal antithetic pairs cancel the linear control exactly.
            if constexpr (normal) {
                observation.control = settings.antithetic ? z * z - 1 : z;
            } else {
                observation.control = option.discount * forward
                    * std::expm1(width * (z - 0.5 * width));
            }
        }

        if (bumps) {
            if (result.requested[delta] || result.requested[gamma]) {
                const double high = up.discounted_payoff(z);
                const double low = down.discounted_payoff(z);
                if (result.requested[delta])
                    value[delta] = (high - low) / (2 * result.differences[delta]->step);
                if (result.requested[gamma]) {
                    const double h = result.differences[gamma]->step;
                    value[gamma] = ((high - value[pv]) + (low - value[pv])) / h / h;
                }
            }
            if (result.requested[vega])
                value[vega] = (wider.discounted_payoff(z) - narrower.discounted_payoff(z))
                    / (2 * result.differences[vega]->step);
        } else if (likelihood) {
            // The second density derivative contains both the squared
            // score and the derivative of the score.
            const double scale = normal ? width : width * inputs.underlying;
            const double centered = z * z - 1 - (normal ? 0 : z * width);
            value[delta] = value[pv] * z / scale;
            value[gamma] = value[pv] * centered / scale / scale;
            value[vega] = value[pv] * centered / inputs.volatility;
        } else if (sign * (terminal - inputs.strike) > 0) {
            const double slope = sign * option.discount;
            if constexpr (normal) {
                value[delta] = slope;
                value[vega] = slope * root_time * z;
            } else {
                value[delta] = slope * terminal / inputs.underlying;
                value[vega] = slope * terminal * root_time * (z - width);
            }
        }
        return observation;
    };

    const auto observe = [&](double z) {
        auto observation = sample(z);
        if (settings.antithetic) {
            const auto opposite = sample(-z);
            for (std::size_t i = pv; i <= vega; ++i)
                observation.values[i] = 0.5 * observation.values[i]
                    + 0.5 * opposite.values[i];
            observation.control = 0.5 * observation.control + 0.5 * opposite.control;
        }
        return observation;
    };

    std::array<double, vega + 1> beta{};
    if (settings.control_pilot_paths) {
        auto pilot = settings;
        pilot.paths = settings.control_pilot_paths;
        using Pilot = RiskMoments<simulation::Covariance>;
        // Stream 2 is disjoint from the production stream, even for the same seed.
        const auto fit = reduce<Pilot>(
            pilot,
            observations(pilot),
            [&](Pilot& moments, double z) {
                const auto point = observe(z);
                for (std::size_t i = pv; i <= vega; ++i)
                    if (result.requested[i])
                        moments.columns[i].add(point.values[i], point.control);
            },
            2
        );

        for (std::size_t i = pv; i <= vega; ++i) {
            if (!result.requested[i]) continue;
            beta[i] = fit.columns[i].coefficient();
            if (!std::isfinite(beta[i]))
                throw NumericalError("nonfinite control coefficient");
            result.control_coefficients[i] = beta[i];
        }
    }

    using Production = RiskMoments<simulation::Moments>;
    const auto totals = reduce<Production>(
        settings,
        result.observations,
        [&](Production& moments, double z) {
            const auto point = observe(z);
            for (std::size_t i = pv; i <= vega; ++i)
                if (result.requested[i])
                    moments.columns[i].add(point.values[i] - beta[i] * point.control);
        }
    );

    for (std::size_t i = pv; i <= vega; ++i) {
        if (!result.requested[i]) continue;
        const auto& moments = totals.columns[i];
        const double error = moments.standard_error();
        if (!std::isfinite(moments.mean) || !std::isfinite(error))
            throw NumericalError("nonfinite simulated risk");
        result.values[i] = moments.mean;
        result.standard_errors[i] = error;
    }
}

} // namespace

void risk(
    Inputs inputs,
    Side side,
    const Measures& requested,
    RiskResult& result
) {
    const auto sign = detail::direction(side);
    const auto* pathwise = std::get_if<Pathwise>(&result.method);
    const auto* likelihood = std::get_if<LikelihoodRatio>(&result.method);
    const auto* paired = std::get_if<PairedBump>(&result.method);
    result.requested = selection(requested, result.method);
    result.requested[pv] = true;

    detail::dispatch(result.model, [&]<Model M>() {
        detail::validate<M>(inputs);
        if (pathwise || paired || likelihood) {
            const auto& simulation = paired ? paired->simulation
                : pathwise ? pathwise->simulation : likelihood->simulation;
            simulate_risk<M>(
                inputs,
                sign,
                simulation,
                paired ? &paired->bumps : nullptr,
                result
            );
            return;
        }

        const auto values = sensitivities<M>(inputs, sign);
        if (!std::isfinite(values[pv])) throw NumericalError("nonfinite price");
        result.values[pv] = values[pv];
        result.right_hand_vega = result.requested[vega] &&
            inputs.volatility == 0 && inputs.maturity > 0;

        if (std::holds_alternative<ExperimentalAD>(result.method)) {
            if (inputs.maturity == 0 || inputs.volatility == 0)
                throw Unsupported("forward AD requires positive maturity and volatility");

            for (std::size_t i = delta; i <= rho; ++i) {
                if (!result.requested[i]) continue;
                const auto derivative = detail::forward_derivative<M>(
                    inputs,
                    sign,
                    static_cast<Measure>(i)
                );
                if (std::isfinite(derivative)) result.values[i] = derivative;
            }
            return;
        }

        if (auto* bumps = std::get_if<FiniteDifference>(&result.method)) {
            differences<M>(inputs, sign, *bumps, values, result);
            return;
        }

        for (std::size_t i = delta; i <= volga; ++i)
            if (result.requested[i] && std::isfinite(values[i]))
                result.values[i] = values[i];
    });
}

BatchRisk risk_batch(const Batch& batch, const Measures& requested, int threads) {
    BatchRisk result{
        .model = batch.model,
        .requested = selection(requested, Analytical{})
    };
    const auto count = batch.strikes.size();
    detail::dispatch(batch.model, [&]<Model M>() {
        const double sign = detail::validate_batch<M>(batch);
        for (std::size_t i = pv; i <= volga; ++i) {
            if (!result.requested[i]) continue;
            result.values[i].resize(count);
            result.available[i].resize(count);
        }

        const auto rows = static_cast<std::ptrdiff_t>(count);
#ifdef _OPENMP
        const int workers = threads;
#pragma omp parallel for schedule(static) num_threads(workers) if(workers > 1 && rows > 4096)
#endif
        for (std::ptrdiff_t j = 0; j < rows; ++j) {
            const auto values = sensitivities<M>(detail::row(batch, j), sign);
            for (std::size_t i = pv; i <= volga; ++i) {
                if (!result.requested[i]) continue;
                result.values[i][j] = values[i];
                result.available[i][j] = std::isfinite(values[i]);
            }
        }
    });
    return result;
}

} // namespace pricer::valuation
