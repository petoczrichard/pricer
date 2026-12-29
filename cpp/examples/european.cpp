#include <pricer/application/engine.hpp>
#include <iomanip>
#include <iostream>

int main() {
    using namespace pricer;

    const auto engine = make_engine();
    PriceRequest request{
        .instrument = EuropeanOption{
            .strike = 100.0,
            .maturity = 1.0,
            .side = Side::call
        },
        .market = MarketSnapshot{
            .rate = 0.05,
            .spot = 100.0,
            .volatility = 0.20
        },
        .model = Model::black_scholes
    };

    std::cout << std::setprecision(12)
              << "Analytical " << engine.price(request).price << '\n';

    request.method = MonteCarlo{
        .paths = 1'000'000,
        .seed = 42
    };
    const auto result = engine.price(request);

    std::cout << "Monte Carlo " << result.price
              << " (SE " << *result.standard_error << ")\n";
}
