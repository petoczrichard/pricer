#include "terminal_detail.hpp"
#include <pricer/numerics/root_finding.hpp>

namespace pricer::valuation {
namespace {

template<Model M>
SolverResult solve(
    Inputs inputs,
    double sign,
    double target,
    SolverSettings settings
) {
    const detail::Valuation<M> option(inputs, sign);
    const double lower_price = option.intrinsic();
    SolverResult result{
        .status = SolverStatus::nonfinite,
        .function_evaluations = 1
    };
    const auto finish = [&](SolverStatus status) {
        result.status = status;
        return result;
    };

    if (!std::isfinite(lower_price)) return result;
    result.residual = lower_price - target;
    if (target < lower_price) return finish(SolverStatus::below_bound);
    if (inputs.maturity == 0) {
        result.poorly_conditioned = true;
        return finish(target == lower_price
            ? SolverStatus::unidentifiable
            : SolverStatus::above_bound);
    }

    if constexpr (M != Model::bachelier) {
        const double underlying_pv = M == Model::black_scholes
            ? inputs.underlying
            : option.discount * inputs.underlying;
        const double cap = sign > 0 ? underlying_pv : option.discount * inputs.strike;
        if (target > cap) return finish(SolverStatus::above_bound);
        if (target == cap) return finish(SolverStatus::no_finite_root);
    }

    result.poorly_conditioned = target - lower_price <= settings.price_tolerance;
    if (target == lower_price) {
        result.volatility = 0;
        result.bracket_width = 0;
        return finish(SolverStatus::zero_volatility);
    }

    const double root_time = std::sqrt(inputs.maturity);
    const auto evaluate = [&](double sigma) {
        ++result.function_evaluations;
        inputs.volatility = sigma;
        const detail::Valuation<M> current(inputs, sign);
        const auto [forward, deviation] = current.distribution;
        if (!std::isfinite(deviation) || deviation == 0)
            return numerics::Evaluation{
                .residual = std::numeric_limits<double>::quiet_NaN(),
                .derivative = 0
            };

        detail::Scores scores{};
        const double price = current.value(&scores);
        constexpr bool normal = M == Model::bachelier;
        const double density = scores.density();

        return numerics::Evaluation{
            .residual = price - target,
            .derivative = current.discount * (normal ? 1.0 : forward)
                * density * root_time
        };
    };

    numerics::Endpoint lower{
        .x = 0,
        .value = {
            .residual = lower_price - target,
            .derivative = 0
        }
    };
    double upper = std::min(settings.initial_guess, settings.max_volatility);
    numerics::Evaluation at_upper{};
    for (;;) {
        if (result.function_evaluations >= settings.max_evaluations)
            return finish(SolverStatus::evaluation_limit);

        at_upper = evaluate(upper);
        if (!std::isfinite(at_upper.residual)) return finish(SolverStatus::nonfinite);
        result.residual = at_upper.residual;
        if (settings.method == SolverMethod::newton || at_upper.residual >= 0) break;
        if (upper == settings.max_volatility)
            return finish(SolverStatus::bracket_exhausted);

        lower = numerics::Endpoint{
            .x = upper,
            .value = at_upper
        };
        upper = std::min(2 * upper, settings.max_volatility);
    }

    const auto endpoint = numerics::Endpoint{
        .x = upper,
        .value = at_upper
    };
    const int limit = std::min(
        settings.max_iterations,
        settings.max_evaluations - result.function_evaluations
    );
    const bool standalone = settings.method == SolverMethod::newton;
    const auto root = standalone
        ? numerics::newton(
            evaluate,
            endpoint,
            0,
            settings.max_volatility,
            settings.price_tolerance,
            settings.volatility_tolerance,
            limit
        )
        : numerics::solve_increasing(
            evaluate,
            lower,
            endpoint,
            settings.price_tolerance,
            settings.volatility_tolerance,
            limit,
            settings.method
        );

    result.iterations = root.iterations;
    if (!standalone) result.bracket_width = root.width;
    result.residual = root.evaluation.residual;
    const double slope = root.evaluation.derivative;
    result.poorly_conditioned = result.poorly_conditioned ||
        !std::isfinite(slope) || slope <= 0 ||
        settings.price_tolerance / slope > 1e-8 * std::max(1.0, root.x);

    switch (root.status) {
        case numerics::RootStatus::converged:
            result.volatility = root.x;
            return finish(SolverStatus::converged);
        case numerics::RootStatus::iterations:
            return finish(result.function_evaluations >= settings.max_evaluations
                ? SolverStatus::evaluation_limit
                : SolverStatus::iteration_limit);
        case numerics::RootStatus::stagnation:
            return finish(SolverStatus::stagnation);
        case numerics::RootStatus::nonfinite:
            return finish(SolverStatus::nonfinite);
    }
    return result;
}

void validate_settings(SolverSettings settings) {
    switch (settings.method) {
        case SolverMethod::newton:
        case SolverMethod::safeguarded_newton:
        case SolverMethod::bisection:
        case SolverMethod::brent_dekker:
            break;
        default:
            throw InputError("invalid root solver");
    }

    for (double value : {
        settings.initial_guess,
        settings.max_volatility,
        settings.price_tolerance,
        settings.volatility_tolerance
    }) {
        if (!std::isfinite(value) || value <= 0)
            throw InputError("solver guesses, caps and tolerances must be finite and positive");
    }
    if (settings.max_iterations < 0 || settings.max_evaluations < 1)
        throw InputError("invalid solver budget");
    if (settings.method == SolverMethod::newton &&
        settings.initial_guess > settings.max_volatility)
        throw InputError("Newton starting guess exceeds max_volatility");
}

} // namespace

SolverResult invert(
    Inputs inputs,
    Model model,
    Side side,
    double target,
    SolverSettings settings
) {
    validate_settings(settings);
    if (!std::isfinite(target)) throw InputError("target price must be finite");
    inputs.volatility = 0;
    const double sign = detail::direction(side);
    return detail::dispatch(model, [&]<Model M>() {
        detail::validate<M>(inputs);
        return solve<M>(inputs, sign, target, settings);
    });
}

std::vector<SolverResult> invert_batch(
    const ImpliedVolatilityBatch& batch,
    int threads
) {
    const auto count = batch.strikes.size();
    if (batch.maturities.size() != count ||
        batch.underlyings.size() != count ||
        batch.rates.size() != count ||
        batch.target_prices.size() != count)
        throw InputError("batch arrays must have equal lengths");

    validate_settings(batch.solver);
    const double sign = detail::direction(batch.side);
    const auto inputs = [&](std::size_t i) {
        return Inputs{
            .strike = batch.strikes[i],
            .maturity = batch.maturities[i],
            .underlying = batch.underlyings[i],
            .volatility = 0,
            .rate = batch.rates[i]
        };
    };

    return detail::dispatch(batch.model, [&]<Model M>() {
        for (std::size_t i = 0; i < count; ++i) {
            try {
                detail::validate<M>(inputs(i));
                if (!std::isfinite(batch.target_prices[i]))
                    throw InputError("target price must be finite");
            } catch (const InputError& error) {
                throw InputError("row " + std::to_string(i) + ": " + error.what());
            }
        }

        std::vector<SolverResult> results(count);
        const auto rows = static_cast<std::ptrdiff_t>(count);
#ifdef _OPENMP
        const int workers = threads;
#pragma omp parallel for schedule(static) num_threads(workers) if(workers > 1 && rows > 256)
#endif
        for (std::ptrdiff_t i = 0; i < rows; ++i)
            results[i] = solve<M>(inputs(i), sign, batch.target_prices[i], batch.solver);

        return results;
    });
}

} // namespace pricer::valuation
