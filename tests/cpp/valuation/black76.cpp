#include <catch2/catch_test_macros.hpp>
#include <pricer/valuation/european.hpp>
#include <limits>

using namespace pricer;

TEST_CASE(
    "Black-76 retains small time values and scaled tails",
    "[valuation]"
) {
    const auto call = [](double forward, double strike, double vol) {
        return valuation::analytical(
            {
                .strike = strike,
                .maturity = 1.,
                .underlying = forward,
                .volatility = vol,
                .rate = 0.
            },
            Model::black76,
            Side::call
        );
    };

    CHECK(std::abs(call(100., 100., 1e-18) / 3.989422804014327e-17 - 1) < 1e-13);
    CHECK(std::abs(call(1e-300, 1e300, 55.) / 9.909192342909523e-301 - 1) < 2e-11);

    const double tiny = std::numeric_limits<double>::denorm_min();
    CHECK(std::abs(call(1e300, 1e300, tiny) / (1e300 * tiny) - 0.3989422804014327) < 1e-14);

    CHECK(call(110., 100., 0.) == 10.);

    CHECK_THROWS_AS(call(-1., 100., .2), InputError);
    CHECK_THROWS_AS(call(100., 0., .2), InputError);
}
