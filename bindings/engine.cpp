#include "bindings.hpp"
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>
#include <limits>
#include <memory>
#include <type_traits>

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

template<class T>
using Output = nb::ndarray<
    nb::numpy,
    T,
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

template<class T>
Output<T> output(std::vector<T> values) {
    auto storage = std::make_unique<std::vector<T>>(std::move(values));
    if (storage->empty()) storage->reserve(1);
    nb::capsule owner(storage.get(), [](void* data) noexcept {
        delete static_cast<std::vector<T>*>(data);
    });

    auto* buffer = storage.release();
    return Output<T>(buffer->data(), {buffer->size()}, owner);
}

struct BatchOutput {
    Model model;
    Columns<std::optional<Output<double>>> values;
    Columns<std::optional<Output<std::uint8_t>>> available;
};

struct InversionOutput {
    std::vector<SolverResult> rows;
    Output<double> volatilities;
    Output<std::uint8_t> converged;
    Output<std::uint8_t> poorly_conditioned;
};

InversionOutput invert_batch(
    const PricingEngine& engine,
    Array strikes,
    Array maturities,
    Array rates,
    Array target_prices,
    Model model,
    const std::string& option_type,
    const OptionalArray& spots,
    const OptionalArray& forwards,
    SolverSettings solver
) {
    const bool uses_spot = model == Model::black_scholes;
    if (uses_spot && (!spots || forwards))
        throw InputError("BlackScholes requires spots only");
    if (!uses_spot && (!forwards || spots))
        throw InputError("forward models require forwards only");

    const ImpliedVolatilityBatch batch{
        .strikes = view(strikes),
        .maturities = view(maturities),
        .underlyings = view(uses_spot ? *spots : *forwards),
        .rates = view(rates),
        .target_prices = view(target_prices),
        .model = model,
        .side = parse_side(option_type),
        .solver = solver
    };

    std::vector<SolverResult> rows;
    std::vector<double> volatilities;
    std::vector<std::uint8_t> converged;
    std::vector<std::uint8_t> poorly_conditioned;
    {
        nb::gil_scoped_release release;
        rows = engine.implied_volatility_batch(batch);
        volatilities.reserve(rows.size());
        converged.reserve(rows.size());
        poorly_conditioned.reserve(rows.size());

        for (const auto& row : rows) {
            volatilities.push_back(row.volatility.value_or(
                std::numeric_limits<double>::quiet_NaN()
            ));
            converged.push_back(row.volatility.has_value());
            poorly_conditioned.push_back(row.poorly_conditioned);
        }
    }

    return {
        .rows = std::move(rows),
        .volatilities = output(std::move(volatilities)),
        .converged = output(std::move(converged)),
        .poorly_conditioned = output(std::move(poorly_conditioned))
    };
}

Batch batch_inputs(
    Array strikes,
    Array maturities,
    Array rates,
    Model model,
    const std::string& option_type,
    const OptionalArray& spots,
    const OptionalArray& forwards,
    const OptionalArray& volatilities,
    const OptionalArray& normal_volatilities
) {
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

    return Batch{
        .strikes = view(strikes),
        .maturities = view(maturities),
        .underlyings = view(uses_spot ? *spots : *forwards),
        .volatilities = view(uses_normal_volatility ? *normal_volatilities : *volatilities),
        .rates = view(rates),
        .model = model,
        .side = parse_side(option_type)
    };
}

template<class Selection>
auto batch_operation(
    const PricingEngine& engine,
    Array strikes,
    Array maturities,
    Array rates,
    Model model,
    const Selection& selection,
    const std::string& option_type,
    const OptionalArray& spots,
    const OptionalArray& forwards,
    const OptionalArray& volatilities,
    const OptionalArray& normal_volatilities
) {
    if constexpr (std::is_same_v<Selection, Method>) {
        if (!std::holds_alternative<Analytical>(selection))
            throw Unsupported("price_batch supports only Analytical");
    }

    const auto batch = batch_inputs(
        strikes,
        maturities,
        rates,
        model,
        option_type,
        spots,
        forwards,
        volatilities,
        normal_volatilities
    );

    if constexpr (std::is_same_v<Selection, Method>) {
        std::vector<double> prices;
        {
            nb::gil_scoped_release release;
            prices = engine.price_batch(batch);
        }
        return output(std::move(prices));
    } else {
        BatchRisk risk;
        {
            nb::gil_scoped_release release;
            risk = engine.greeks_batch(batch, selection);
        }

        BatchOutput result{.model = risk.model};
        for (std::size_t i = 0; i < risk.requested.size(); ++i) {
            if (!risk.requested[i]) continue;
            result.values[i] = output(std::move(risk.values[i]));
            result.available[i] = output(std::move(risk.available[i]));
        }
        return result;
    }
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

    bind_risk_types(module);
    nb::class_<BatchOutput> batch(module, "BatchRisk");
    batch.def_ro("model", &BatchOutput::model);
    batch.def("unit", [](const BatchOutput& result, Measure measure) {
        return risk_unit(result.model, measure);
    }, "measure"_a);
    batch.def("available", [](const BatchOutput& result, Measure measure) {
        return result.available.at(index_of(measure));
    }, "measure"_a);

    for (auto measure : {
        Measure::price,
        Measure::delta,
        Measure::gamma,
        Measure::vega,
        Measure::theta,
        Measure::rho,
        Measure::vanna,
        Measure::volga
    }) {
        batch.def_prop_ro(
            measure_name(measure),
            [measure](const BatchOutput& result) {
                return result.values[index_of(measure)];
            },
            nb::rv_policy::reference
        );
    }

    nb::class_<PricingEngine> engine(module, "PricingEngine");
    engine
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
            &batch_operation<Method>,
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

    bind_risk(engine);
    nb::class_<InversionOutput>(module, "BatchSolverResult")
        .def_ro("volatilities", &InversionOutput::volatilities, nb::rv_policy::reference)
        .def_ro("converged", &InversionOutput::converged, nb::rv_policy::reference)
        .def_ro(
            "poorly_conditioned",
            &InversionOutput::poorly_conditioned,
            nb::rv_policy::reference
        )
        .def("__len__", [](const InversionOutput& result) {
            return result.rows.size();
        })
        .def("__getitem__", [](const InversionOutput& result, std::size_t index) {
            if (index >= result.rows.size()) throw nb::index_error();
            return result.rows[index];
        });

    engine.def(
        "implied_volatility_batch",
        &invert_batch,
        nb::kw_only(),
        "strikes"_a.noconvert(),
        "maturities"_a.noconvert(),
        "rates"_a.noconvert(),
        "target_prices"_a.noconvert(),
        "model"_a,
        "option_type"_a = "call",
        "spots"_a.noconvert() = nb::none(),
        "forwards"_a.noconvert() = nb::none(),
        "solver"_a = SolverSettings{},
        "Invert contiguous float64 quotes in input order. Failed roots are NaN. "
        "Index the result for full diagnostics. Keep inputs unchanged during execution."
    );
    engine.def(
        "greeks_batch",
        &batch_operation<Measures>,
        nb::kw_only(),
        "strikes"_a.noconvert(),
        "maturities"_a.noconvert(),
        "rates"_a.noconvert(),
        "model"_a,
        "requested"_a = Measures{},
        "option_type"_a = "call",
        "spots"_a.noconvert() = nb::none(),
        "forwards"_a.noconvert() = nb::none(),
        "volatilities"_a.noconvert() = nb::none(),
        "normal_volatilities"_a.noconvert() = nb::none(),
        "Analytical columns in input order. Keep arrays unchanged during the call. "
        "available(measure) returns a uint8 mask, or None for omitted columns."
    );
}

} // namespace pricer::bindings
