#include <pricer/application/engine.hpp>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>

#include <memory>

namespace nb = nanobind;
using namespace nb::literals;
using namespace pricer;

namespace {
using Array = nb::ndarray<nb::numpy, const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Output = nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

std::span<const double> view(const Array& array) {
    if (reinterpret_cast<std::uintptr_t>(array.data()) % alignof(double))
        throw InputError("batch arrays must be aligned for float64");
    return {array.data(), array.size()};
}

Output batch(const PricingEngine& engine, Array strikes, Array maturities, Array underlyings,
             Array volatilities, Array rates, Model model, Side side) {
    const Batch inputs{view(strikes), view(maturities), view(underlyings),
                       view(volatilities), view(rates), model, side};
    auto values = std::make_unique<std::vector<double>>();
    {
        nb::gil_scoped_release release;
        *values = engine.price_batch(inputs);
    }
    // Keep storage alive through NumPy's base object, including empty results.
    if (values->empty()) values->reserve(1);
    nb::capsule owner(values.get(), [](void* p) noexcept {
        delete static_cast<std::vector<double>*>(p);
    });
    auto* storage = values.release();
    return Output(storage->data(), {storage->size()}, owner);
}

PriceResult price(const PricingEngine& engine, double strike, double maturity,
                  std::optional<double> settlement, Side side, double rate,
                  std::optional<double> spot, std::optional<double> forward,
                  std::optional<double> volatility, std::optional<double> normal_volatility,
                  const std::string& currency, std::uint64_t version, Model model,
                  const Method& method) {
    EuropeanOption option{strike, maturity, side};
    if (settlement) option.settlement = Maturity{*settlement};
    return engine.price({option, MarketSnapshot{rate, spot, forward, volatility,
                         normal_volatility, {}, currency, version}, model, method});
}
} // namespace

NB_MODULE(_native, m) {
    nb::exception<InputError> input(m, "InputError", PyExc_ValueError);
    nb::exception<Unsupported>(m, "Unsupported", input.ptr());
    nb::exception<NumericalError>(m, "NumericalError", PyExc_ArithmeticError);
    nb::enum_<Side>(m, "Side")
        .value("CALL", Side::call).value("PUT", Side::put);
    nb::enum_<Model>(m, "Model")
        .value("BLACK_SCHOLES", Model::black_scholes)
        .value("BLACK76", Model::black76)
        .value("BACHELIER", Model::bachelier);

    nb::class_<Analytical>(m, "Analytical").def(nb::init<>());
    nb::class_<MonteCarlo>(m, "MonteCarlo")
        .def("__init__", [](MonteCarlo* self, std::uint64_t paths, std::uint64_t seed,
                            bool antithetic, int threads) {
            new (self) MonteCarlo{paths, seed, antithetic, threads};
        }, "paths"_a = 100'000, "seed"_a = 42, "antithetic"_a = false, "threads"_a = 0)
        .def_ro("paths", &MonteCarlo::paths)
        .def_ro("seed", &MonteCarlo::seed)
        .def_ro("antithetic", &MonteCarlo::antithetic)
        .def_ro("threads", &MonteCarlo::threads);

    nb::class_<PriceResult>(m, "PriceResult")
        .def_ro("price", &PriceResult::price)
        .def_ro("currency", &PriceResult::currency)
        .def_ro("snapshot_version", &PriceResult::snapshot_version)
        .def_ro("model", &PriceResult::model)
        .def_ro("method", &PriceResult::method)
        .def_ro("standard_error", &PriceResult::standard_error)
        .def_ro("confidence_interval", &PriceResult::confidence_interval)
        .def_ro("execution_time", &PriceResult::execution_time);

    nb::class_<PricingEngine>(m, "Engine")
        .def("__init__", [](PricingEngine* self, int threads) {
            new (self) PricingEngine(make_engine({threads}));
        })
        .def("price", &price, "strike"_a, "maturity"_a, "settlement"_a.none(),
             "side"_a, "rate"_a, "spot"_a.none(), "forward"_a.none(),
             "volatility"_a.none(), "normal_volatility"_a.none(), "currency"_a,
             "version"_a, "model"_a, "method"_a, nb::call_guard<nb::gil_scoped_release>())
        .def("price_batch", &batch, "strikes"_a.noconvert(), "maturities"_a.noconvert(),
             "underlyings"_a.noconvert(), "volatilities"_a.noconvert(),
             "rates"_a.noconvert(), "model"_a, "side"_a);

    m.attr("has_openmp") = valuation::has_openmp();
    m.attr("block_size") = valuation::block_size;
    m.attr("rng") = valuation::rng;
    m.attr("compiler") = valuation::compiler();
    m.attr("floating_point_options") = valuation::floating_point_options();
}
