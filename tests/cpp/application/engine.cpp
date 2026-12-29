#include <catch2/catch_test_macros.hpp>
#include <pricer/application/engine.hpp>
#include <limits>

using namespace pricer;

TEST_CASE("Engine resolves required market fields and reports snapshot metadata", "[application]") {
    const auto engine = make_engine();
    PriceRequest request{EuropeanOption{100., 1.},
                         MarketSnapshot{.rate = .05, .spot = 100., .volatility = .2, .version = 7},
                         Model::black_scholes};
    const auto result = engine.price(request);
    CHECK(result.snapshot_version == 7);
    CHECK(result.currency == "USD");
    CHECK_FALSE(result.standard_error);
    CHECK_FALSE(result.confidence_interval);
    request.instrument.settlement = 1.1;
    CHECK_THROWS_AS(engine.price(request), Unsupported);
    request.instrument.settlement.reset();
    request.model = Model::black76;
    CHECK_THROWS_AS(engine.price(request), InputError);
    CHECK_THROWS_AS(make_engine({0}), InputError);
}

TEST_CASE("All models satisfy parity and monotonicity in strike", "[application]") {
    const auto engine = make_engine();
    const MarketSnapshot market{.rate = .05, .spot = 100., .forward = 100. * std::exp(.05),
                                .volatility = .2, .normal_volatility = 20.};
    for (auto model : {Model::black_scholes, Model::black76, Model::bachelier}) {
        double last_call = 100., last_put = 0.;
        for (double strike : {50., 80., 100., 120., 150.}) {
            CAPTURE(model, strike);
            const double call = engine.price({{strike, 1.}, market, model}).price;
            const double put = engine.price({{strike, 1., Side::put}, market, model}).price;
            CHECK(std::abs(call - put - (100. - strike * std::exp(-.05))) < 1e-12);
            CHECK(call <= last_call);
            CHECK(put >= last_put);
            last_call = call;
            last_put = put;
        }
    }
}

TEST_CASE("Native batches preserve order and reject malformed rows", "[application]") {
    const auto engine = make_engine();
    const double strikes[]{120., 80.}, years[]{1., 1.}, spots[]{100., 100.}, rates[]{.05, .05};
    double vols[]{.2, .2};
    Batch batch{strikes, years, spots, vols, rates, Model::black_scholes};
    const auto prices = engine.price_batch(batch);
    REQUIRE(prices.size() == 2);
    for (int i = 0; i < 2; ++i) {
        const MarketSnapshot market{.rate = rates[i], .spot = spots[i], .volatility = vols[i]};
        CHECK(prices[i] == engine.price({{strikes[i], 1.}, market, batch.model}).price);
    }
    vols[1] = std::numeric_limits<double>::quiet_NaN();
    CHECK_THROWS_AS(engine.price_batch(batch), InputError);
    vols[1] = .2;
    batch.rates = batch.rates.first(1);
    CHECK_THROWS_AS(engine.price_batch(batch), InputError);
}

TEST_CASE("Invalid terms fail at the native engine boundary", "[application]") {
    const auto engine = make_engine();
    const EuropeanOption option{100., 1.};
    const MarketSnapshot market{.rate = 0., .spot = 100., .volatility = .2};
    const auto model = Model::black_scholes;
    CHECK_THROWS_AS(engine.price({{100., -1.}, market, model}), InputError);
    CHECK_THROWS_AS(engine.price({option, market, model, MonteCarlo{.threads = -1}}), InputError);
    const MarketSnapshot bad_currency{.rate = 0., .spot = 100., .volatility = .2, .currency = "usd"};
    CHECK_THROWS_AS(engine.price({option, bad_currency, model}), InputError);
    const MarketSnapshot bad_vol{.rate = 0., .spot = 100., .volatility = -.1};
    CHECK_THROWS_AS(engine.price({option, bad_vol, model}), InputError);
    const MarketSnapshot missing_normal{.rate = 0., .forward = 100., .volatility = .2};
    CHECK_THROWS_AS(engine.price({option, missing_normal, Model::bachelier}), InputError);
}
