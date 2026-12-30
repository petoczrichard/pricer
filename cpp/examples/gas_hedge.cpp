#include <pricer/application/engine.hpp>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numbers>

namespace {

double reference_premium(double strike) {
    const double d1 = std::log(4.0 / strike) / 0.4 + 0.2;
    const double d2 = d1 - 0.4;

    return (
        4.0 * (1.0 + std::erf(d1 / std::numbers::sqrt2))
        - strike * (1.0 + std::erf(d2 / std::numbers::sqrt2))
    ) / 2.0;
}

} // namespace

int main() {
    using namespace pricer;
    const auto engine = make_engine();
    constexpr auto model = Model::black76;
    constexpr double volume = 1'000;
    constexpr std::array strikes{
        3.5,
        4.0,
        4.5
    };
    constexpr std::array maturities{
        1.0,
        1.0,
        1.0
    };
    constexpr std::array forwards{
        4.0,
        4.0,
        4.0
    };
    constexpr std::array<double, 3> rates{};
    std::array<double, 3> volatilities{};

    for (std::size_t i = 0; i < strikes.size(); ++i) {
        const auto inversion = engine.implied_volatility({
            .instrument = {
                .strike = strikes[i],
                .maturity = 1.0
            },
            .market = {
                .rate = 0,
                .forward = 4.0
            },
            .model = model,
            .target_price = reference_premium(strikes[i])
        });
        if (!inversion.volatility || inversion.poorly_conditioned)
            throw NumericalError("unreliable gas quote");

        volatilities[i] = *inversion.volatility;
    }

    const auto strip = engine.greeks_batch({
        .strikes = strikes,
        .maturities = maturities,
        .underlyings = forwards,
        .volatilities = volatilities,
        .rates = rates,
        .model = model,
        .side = Side::call
    });
    const auto& prices = strip.values[index_of(Measure::price)];
    const auto& deltas = strip.values[index_of(Measure::delta)];
    const double gamma = strip.values[index_of(Measure::gamma)][1];
    const double hedge = -volume * deltas[1];
    const EuropeanOption option{
        .strike = 4.0,
        .maturity = 1.0
    };

    std::cout << std::setprecision(10) << "Strike, IV, premium, forward delta\n";
    for (std::size_t i = 0; i < strikes.size(); ++i)
        std::cout << strikes[i] << ' ' << volatilities[i] << ' '
                  << prices[i] << ' ' << deltas[i] << '\n';

    std::cout << "Forward hedge " << hedge << " MMBtu\n"
              << "Move, option P&L, hedge P&L, combined P&L, gamma estimate (USD)\n";
    for (double move : {-0.50, -0.01, 0.01, 0.50}) {
        const auto shocked = engine.price({
            .instrument = option,
            .market = {
                .rate = 0,
                .forward = 4.0 + move,
                .volatility = volatilities[1]
            },
            .model = model
        });
        const double change = volume * (shocked.price - prices[1]);
        const double offset = hedge * move;

        std::cout << move << ' ' << change << ' ' << offset << ' '
                  << change + offset << ' ' << 0.5 * volume * gamma * move * move << '\n';
    }

    const MonteCarlo simulation{
        .paths = 1'000'000,
        .seed = 42,
        .antithetic = true
    };
    const auto report = [&](const char* name, RiskMethod method) {
        const auto risk = engine.greeks({
            .instrument = option,
            .market = {
                .rate = 0,
                .forward = 4.0,
                .volatility = volatilities[1]
            },
            .model = model,
            .method = method
        });

        std::cout << name;
        for (auto measure : {Measure::delta, Measure::vega}) {
            std::cout << ' ' << risk[measure].value();
            if (const auto error = risk.standard_errors[index_of(measure)])
                std::cout << " (SE " << *error << ')';
        }
        std::cout << '\n';
    };

    std::cout << "Delta and vega, seed " << simulation.seed << '\n';
    report("Analytical", Analytical{});
    report("Finite difference", FiniteDifference{});
    report("Paired bump", PairedBump{.simulation = simulation});
    report("Pathwise", Pathwise{.simulation = simulation});
}
