#include <catch2/catch_test_macros.hpp>
#include <pricer/application/engine.hpp>
#include <pricer/valuation/european.hpp>

using namespace pricer;

TEST_CASE(
    "Monte Carlo replay is exact across block and wave boundaries",
    "[parallel]"
) {
    const auto serial = make_engine();
    const auto parallel = make_engine({.threads = valuation::has_openmp() ? 4 : 1});

    if (!valuation::has_openmp())
        CHECK_THROWS_AS(make_engine({.threads = 2}), Unsupported);

    constexpr int block = valuation::block_size, wave = 256 * block;

    for (bool paired : {false, true}) {
        for (int n : {2, 3, block - 1, block, block + 1, 1000000, wave - 1, wave, wave + 1}) {
            CAPTURE(n, paired);

            const MonteCarlo mc{
                .paths = std::uint64_t(n) * (paired ? 2 : 1),
                .antithetic = paired
            };
            const PriceRequest request{
                .instrument = EuropeanOption{
                    .strike = 100.,
                    .maturity = 1.
                },
                .market = MarketSnapshot{
                    .rate = .05,
                    .spot = 100.,
                    .volatility = .2
                },
                .model = Model::black_scholes,
                .method = mc
            };

            const auto expected = serial.price(request);
            const auto actual = parallel.price(request);

            REQUIRE(expected.standard_error.has_value());
            CHECK(actual.price == expected.price);
            CHECK(actual.standard_error == expected.standard_error);

            if (n == 1000000 && !paired)
                CHECK(
                    std::abs(expected.price - 10.4505835722)
                    < 4 * *expected.standard_error
                );
        }
    }
}
