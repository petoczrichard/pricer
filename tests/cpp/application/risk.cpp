#include <catch2/catch_test_macros.hpp>
#include <pricer/application/engine.hpp>
#include <pricer/numerics/dual.hpp>
#include <pricer/simulation/terminal.hpp>
#include <pricer/valuation/european.hpp>

using namespace pricer;

namespace {

const EuropeanOption call{
    .strike = 100,
    .maturity = 1.0
};

const MarketSnapshot market{
    .rate = 0.05,
    .spot = 100,
    .volatility = 0.2
};

RiskResult calculate(RiskMethod method, int threads = 1) {
    return make_engine({.threads = threads}).greeks({
        .instrument = call,
        .market = market,
        .model = Model::black_scholes,
        .method = method
    });
}

} // namespace

TEST_CASE("European risk satisfies the pricing PDE and mixed derivative references") {
    const auto result = calculate(Analytical{});
    const double residual = result[Measure::theta].value()
        + 200 * result[Measure::gamma].value()
        + 5 * result[Measure::delta].value()
        - 0.05 * result[Measure::price].value();

    CHECK(std::abs(residual) < 1e-12);
    CHECK(std::abs(result[Measure::vanna].value() + 0.28143026) < 1e-8);
    CHECK(std::abs(result[Measure::volga].value() - 9.850059106) < 1e-8);

    const auto numerical = calculate(FiniteDifference{
        .scheme = DifferenceScheme::richardson,
        .adaptive = true
    });
    for (auto measure : {Measure::gamma, Measure::vanna, Measure::volga}) {
        CAPTURE(measure);
        REQUIRE(numerical.differences[index_of(measure)]->extrapolated);
        CHECK(std::abs(numerical[measure].value() - result[measure].value()) < 2e-5);
    }
}

TEST_CASE("Solvers recover a noninitial volatility and respect their limits") {
    for (auto method : {
        SolverMethod::bisection,
        SolverMethod::brent_dekker,
        SolverMethod::newton,
        SolverMethod::safeguarded_newton
    }) {
        CAPTURE(method);
        ImpliedVolatilityRequest request{
            .instrument = call,
            .market = {
                .rate = 0.05,
                .spot = 100
            },
            .model = Model::black_scholes,
            .target_price = 10.450583572185565,
            .solver = {
                .initial_guess = 0.13,
                .method = method
            }
        };

        const auto result = make_engine().implied_volatility(request);
        REQUIRE(result.status == SolverStatus::converged);
        CHECK(std::abs(result.volatility.value() - 0.2) < 1e-10);
        CHECK(std::abs(result.residual.value()) <= request.solver.price_tolerance);

        request.solver.max_iterations = 0;
        const auto limited = make_engine().implied_volatility(request);
        CHECK(limited.status == SolverStatus::iteration_limit);
        CHECK_FALSE(limited.volatility.has_value());
    }
}

TEST_CASE("Risk estimates and independent pilot fits replay across workers") {
    const MonteCarlo settings{
        .paths = 100'002,
        .seed = 42,
        .antithetic = true,
        .control_pilot_paths = 20'000
    };
    const RiskMethod methods[]{
        Pathwise{.simulation = settings},
        PairedBump{.simulation = settings},
        LikelihoodRatio{.simulation = settings}
    };

    for (const auto& method : methods) {
        const auto a = calculate(method);
        const auto b = calculate(method, valuation::has_openmp() ? 4 : 1);
        CHECK(a.observations == 50'001);
        CHECK(a.values == b.values);
        CHECK(a.standard_errors == b.standard_errors);
        CHECK(a.control_coefficients == b.control_coefficients);
        CHECK(a.control_coefficients[index_of(Measure::delta)].has_value());
    }

    const auto price = make_engine().price({
        .instrument = call,
        .market = market,
        .model = Model::black_scholes,
        .method = settings
    });
    CHECK(price.price == calculate(methods[0])[Measure::price].value());
}

TEST_CASE("Covariance merges retain the slope and handle constant controls") {
    simulation::Covariance left;
    simulation::Covariance right;
    for (int i = 0; i < 10; ++i)
        (i < 3 ? left : right).add(5 - 2 * i, i);

    left.merge(right);
    CHECK(left.count == 10);
    CHECK(std::abs(left.coefficient() + 2) < 1e-14);

    simulation::Covariance constant;
    constant.add(2, 1);
    constant.add(7, 1);
    CHECK(constant.coefficient() == 0);
}

TEST_CASE("Dual propagation through elementary functions") {
    const numerics::Dual x{
        .value = 4,
        .derivative = 1
    };
    const auto y = exp(log(x)) * sqrt(x);
    CHECK(std::abs(y.value - 8) < 1e-14);
    CHECK(std::abs(y.derivative - 3) < 1e-14);
}
