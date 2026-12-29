#include <catch2/catch_test_macros.hpp>
#include <pricer/domain/european.hpp>

using namespace pricer;

TEST_CASE(
    "European payoff respects side and strike",
    "[domain]"
) {
    const EuropeanOption call{
        .strike = 100.,
        .maturity = 1.
    };
    const EuropeanOption put{
        .strike = 100.,
        .maturity = 1.,
        .side = Side::put
    };

    for (double spot : {90., 100., 110.}) {
        CHECK(call.payoff(spot) == std::max(spot - 100., 0.));
        CHECK(put.payoff(spot) == std::max(100. - spot, 0.));
    }
}
