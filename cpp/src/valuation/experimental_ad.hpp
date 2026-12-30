#pragma once

#include <pricer/numerics/dual.hpp>
#include <pricer/valuation/european.hpp>

namespace pricer::valuation::detail {

// Differentiate the full smooth expression even at forward == strike.
// The ATM price shortcut only agrees along that equality constraint.
template<Model M>
double forward_derivative(Inputs inputs, double sign, Measure seed) {
    using numerics::Dual;
    const auto variable = [&](double value, Measure measure) {
        return Dual{
            .value = value,
            .derivative = measure == seed ? 1.0 : 0.0
        };
    };

    const auto underlying = variable(inputs.underlying, Measure::delta);
    const auto volatility = variable(inputs.volatility, Measure::vega);
    const auto rate = variable(inputs.rate, Measure::rho);
    const auto maturity = variable(inputs.maturity, Measure::theta);
    const Dual strike{.value = inputs.strike};
    const Dual side{.value = sign};
    const auto discount = exp(Dual{.value = -1} * rate * maturity);
    const auto forward = M == Model::black_scholes ? underlying / discount : underlying;
    const auto width = volatility * sqrt(maturity);

    Dual price{};
    if constexpr (M == Model::bachelier) {
        const auto gap = side * (forward - strike);
        const auto score = gap / width;
        price = discount * (gap * normal_cdf(score) + width * normal_density(score));
    } else {
        const auto d1 = (log(forward) - log(strike)) / width + Dual{.value = 0.5} * width;
        const auto d2 = d1 - width;
        price = discount * side * (
            forward * normal_cdf(side * d1) - strike * normal_cdf(side * d2)
        );
    }

    return seed == Measure::theta ? -price.derivative : price.derivative;
}

} // namespace pricer::valuation::detail
