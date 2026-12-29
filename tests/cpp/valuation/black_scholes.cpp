#include <catch2/catch_test_macros.hpp>
#include <pricer/valuation/european.hpp>

using namespace pricer;

TEST_CASE(
    "Black-Scholes matches reference and equivalent forward prices",
    "[valuation]"
) {
    valuation::Inputs in{
        .strike = 100.,
        .maturity = 1.,
        .underlying = 100.,
        .volatility = .2,
        .rate = .05
    };
    const auto model = Model::black_scholes;

    CHECK(std::abs(valuation::analytical(in, model, Side::call) - 10.4505835722) < 1e-9);

    for (double strike : {50., 100., 150.}) {
        in.strike = strike;
        auto forward = in;
        forward.underlying *= std::exp(.05);

        for (auto side : {Side::call, Side::put}) {
            CHECK(std::abs(valuation::analytical(in, model, side) -
                           valuation::analytical(forward, Model::black76, side)) < 1e-12);
        }
    }
}

TEST_CASE(
    "Black-Scholes rejects invalid spot and unrepresentable forwards",
    "[valuation]"
) {
    for (auto [spot, rate] : {std::pair{0., .05}, {1e100, 700.}, {1e-100, -700.}}) {
        const valuation::Inputs in{
            .strike = 100.,
            .maturity = 1.,
            .underlying = spot,
            .volatility = .2,
            .rate = rate
        };

        CHECK_THROWS_AS(
            valuation::analytical(in, Model::black_scholes, Side::put),
            InputError
        );
    }
}
