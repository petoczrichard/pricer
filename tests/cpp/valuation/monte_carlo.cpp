#include <catch2/catch_test_macros.hpp>
#include <pricer/application/engine.hpp>
#include <pricer/simulation/terminal.hpp>

using namespace pricer;

TEST_CASE(
    "Antithetic standard error counts independent pair means",
    "[valuation]"
) {
    const auto [z0, z1] = simulation::normals(42, 0);
    const auto engine = make_engine();

    PriceRequest request{
        .instrument = EuropeanOption{
            .strike = 100.,
            .maturity = 1.
        },
        .market = MarketSnapshot{
            .rate = .05,
            .spot = 100.,
            .volatility = .2
        },
        .model = Model::black_scholes
    };

    CHECK(std::abs(engine.price(request).price - 10.4505835722) < 1e-9);

    request.method = MonteCarlo{
        .paths = 4,
        .antithetic = true
    };
    const auto result = engine.price(request);

    const auto pair_mean = [&](double z) {
        const auto payoff = [&](double draw) {
            return request.instrument.payoff(100 * std::exp(.03 + .2 * draw));
        };

        return .5 * std::exp(-.05) * (payoff(z) + payoff(-z));
    };

    const double a = pair_mean(z0), b = pair_mean(z1);

    CHECK(std::abs(result.price - (a + b) / 2) < 1e-12);
    CHECK(std::abs(result.standard_error.value() - std::abs(a - b) / 2) < 1e-12);
}

TEST_CASE(
    "Simulation checks sample sizes and deterministic limits",
    "[valuation]"
) {
    const auto engine = make_engine();

    PriceRequest request{
        .instrument = EuropeanOption{
            .strike = 105.,
            .maturity = 0.,
            .side = Side::put
        },
        .market = MarketSnapshot{
            .rate = .05,
            .spot = 100.,
            .volatility = .2
        },
        .model = Model::black_scholes,
        .method = MonteCarlo{}
    };

    const auto expired = engine.price(request);
    CHECK(expired.price == 5.);
    CHECK(expired.standard_error == 0.);

    for (int paths : {0, 1, 2, 5}) {
        request.method = MonteCarlo{
            .paths = static_cast<std::uint64_t>(paths),
            .antithetic = true
        };

        CHECK_THROWS_AS(engine.price(request), InputError);
    }
}
