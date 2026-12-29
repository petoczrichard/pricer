#include <catch2/catch_test_macros.hpp>
#include <pricer/valuation/european.hpp>
#include <numbers>

using namespace pricer;

TEST_CASE("Bachelier accepts negative forwards and uses absolute volatility", "[valuation]") {
    const valuation::Inputs in{-10., 4., -10., 2., .03};
    const double expected = std::exp(-.12) * 4 / std::sqrt(2 * std::numbers::pi);
    for (auto side : {Side::call, Side::put})
        CHECK(std::abs(valuation::analytical(in, Model::bachelier, side) - expected) < 1e-14);
}
