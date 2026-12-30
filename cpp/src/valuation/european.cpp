#include "terminal_detail.hpp"

namespace pricer::valuation {
using namespace detail;

namespace {

template<Model PricingModel>
Estimate run(Inputs inputs, double payoff_sign, MonteCarlo settings) {
    validate<PricingModel>(inputs);

    const auto observation_count = observations(settings);

    const Valuation<PricingModel> valuation(inputs, payoff_sign);
    if (valuation.distribution.deviation == 0)
        return {
            .price = valuation.intrinsic(),
            .standard_error = 0.0
        };

    if (settings.control_pilot_paths) {
        RiskResult result{
            .model = PricingModel,
            .method = Pathwise{.simulation = settings}
        };
        risk(
            inputs,
            payoff_sign > 0 ? Side::call : Side::put,
            {Measure::price},
            result
        );
        return {
            .price = *result[Measure::price],
            .standard_error = *result.standard_errors[index_of(Measure::price)]
        };
    }

    const auto overall_moments = reduce<simulation::Moments>(
        settings,
        observation_count,
        [&](simulation::Moments& moments, double draw) {
            const double value = valuation.discounted_payoff(draw);
            moments.add(settings.antithetic
                ? 0.5 * value + 0.5 * valuation.discounted_payoff(-draw)
                : value);
        }
    );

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
    return dispatch(batch.model, [&]<Model PricingModel>() {
        const double payoff_sign = validate_batch<PricingModel>(batch);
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
