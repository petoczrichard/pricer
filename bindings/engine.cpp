#include "bindings.hpp"
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>

#include <memory>

namespace nb = nanobind;
using namespace nb::literals;

namespace pricer::bindings {
namespace {

using Array = nb::ndarray<
    nb::numpy,
    const double,
    nb::ndim<1>,
    nb::c_contig,
    nb::device::cpu
>;

using Output = nb::ndarray<
    nb::numpy,
    double,
    nb::ndim<1>,
    nb::c_contig,
    nb::device::cpu
>;

std::span<const double> view(const Array& array) {
    if (reinterpret_cast<std::uintptr_t>(array.data()) % alignof(double))
        throw InputError("batch arrays must be aligned for float64");

    return {array.data(), array.size()};
}

using OptionalArray = std::optional<Array>;

Output price_batch(
    const PricingEngine& engine,
    Array strikes,
    Array maturities,
    Array rates,
    Model model,
    const Method& method,
    const std::string& option_type,
    const OptionalArray& spots,
    const OptionalArray& forwards,
    const OptionalArray& volatilities,
    const OptionalArray& normal_volatilities
) {
    if (!std::holds_alternative<Analytical>(method))
        throw Unsupported("price_batch supports only Analytical");

    const bool uses_spot = model == Model::black_scholes;
    if (uses_spot && (!spots || forwards))
        throw InputError("BlackScholes requires spots only");
    if (!uses_spot && (!forwards || spots))
        throw InputError("forward models require forwards only");

    const bool uses_normal_volatility = model == Model::bachelier;
    if (uses_normal_volatility && (!normal_volatilities || volatilities))
        throw InputError("Bachelier requires normal_volatilities only");
    if (!uses_normal_volatility && (!volatilities || normal_volatilities))
        throw InputError("lognormal models require volatilities only");

    const Batch batch_inputs{
        .strikes = view(strikes),
        .maturities = view(maturities),
        .underlyings = view(uses_spot ? *spots : *forwards),
        .volatilities = view(uses_normal_volatility ? *normal_volatilities : *volatilities),
        .rates = view(rates),
        .model = model,
        .side = parse_side(option_type)
    };

    auto prices = std::make_unique<std::vector<double>>();
    {
        nb::gil_scoped_release release_gil;
        *prices = engine.price_batch(batch_inputs);
    }

    // Keep storage alive through NumPy's base object, including empty results.
    if (prices->empty()) prices->reserve(1);
    nb::capsule storage_owner(prices.get(), [](void* price_vector) noexcept {
        delete static_cast<std::vector<double>*>(price_vector);
    });

    auto* price_storage = prices.release();
    return Output(price_storage->data(), {price_storage->size()}, storage_owner);
}

PriceResult price(
    const PricingEngine& engine,
    const EuropeanOption& instrument,
    const MarketSnapshot& market,
    Model model,
    const Method& method
) {
    return engine.price({
        .instrument = instrument,
        .market = market,
        .model = model,
        .method = method
    });
}

} // namespace

void bind_engine(nb::module_& module) {
    nb::class_<PriceResult>(module, "PriceResult")
        .def_ro("price", &PriceResult::price)
        .def_ro("currency", &PriceResult::currency)
        .def_ro("snapshot_version", &PriceResult::snapshot_version)
        .def_ro("model", &PriceResult::model)
        .def_ro("method", &PriceResult::method)
        .def_ro("standard_error", &PriceResult::standard_error)
        .def_ro("confidence_interval", &PriceResult::confidence_interval)
        .def_ro("execution_time", &PriceResult::execution_time);

    nb::class_<PricingEngine>(module, "PricingEngine")
        .def("__init__", [](PricingEngine* self, int threads) {
            new (self) PricingEngine(make_engine({.threads = threads}));
        }, "threads"_a = 1)
        .def(
            "price",
            &price,
            "instrument"_a,
            "market"_a,
            "model"_a,
            "method"_a = Analytical{},
            nb::call_guard<nb::gil_scoped_release>(),
            "Return PV per contract. Monte Carlo intervals use a 95% normal approximation."
        )
        .def(
            "price_batch",
            &price_batch,
            nb::kw_only(),
            "strikes"_a.noconvert(),
            "maturities"_a.noconvert(),
            "rates"_a.noconvert(),
            "model"_a,
            "method"_a = Analytical{},
            "option_type"_a = "call",
            "spots"_a.noconvert() = nb::none(),
            "forwards"_a.noconvert() = nb::none(),
            "volatilities"_a.noconvert() = nb::none(),
            "normal_volatilities"_a.noconvert() = nb::none(),
            "Price a homogeneous batch in order using contiguous 1D float64 arrays. "
            "Maturities are years. Bachelier uses absolute price units per sqrt(year). "
            "Keep arrays unchanged during the call, including from other threads."
        );
}

} // namespace pricer::bindings
