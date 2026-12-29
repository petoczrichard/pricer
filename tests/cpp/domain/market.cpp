#include <catch2/catch_test_macros.hpp>
#include <pricer/domain/european.hpp>

using namespace pricer;
using namespace std::chrono;

TEST_CASE(
    "ACT/365F counts leap days and accepts explicit year fractions",
    "[domain]"
) {
    const Date start = year{2024}/January/1;
    const MarketSnapshot market{
        .rate = 0.,
        .as_of = start
    };

    CHECK(market.years(Date{year{2025}/January/1}) == 366. / 365.);
    CHECK(market.years(start) == 0.);
    CHECK(market.years(.25) == .25);

    CHECK_THROWS_AS(MarketSnapshot{.rate = 0.}.years(start), InputError);
}
