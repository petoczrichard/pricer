#include "bindings.hpp"

#include <datetime.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>

namespace nb = nanobind;
using namespace nb::literals;

// Preserve calendar dates without converting through timestamps or local time.
namespace nanobind::detail {
template<> struct type_caster<pricer::Date> {
    NB_TYPE_CASTER(pricer::Date, const_name("datetime.date"))

    bool from_python(handle source, std::uint8_t, cleanup_list*) noexcept {
        if (!PyDate_Check(source.ptr())) return false;

        value = std::chrono::year{PyDateTime_GET_YEAR(source.ptr())}
              / PyDateTime_GET_MONTH(source.ptr())
              / PyDateTime_GET_DAY(source.ptr());

        return true;
    }

    static handle from_cpp(pricer::Date date, rv_policy, cleanup_list*) noexcept {
        const std::chrono::year_month_day calendar{date};

        return PyDate_FromDate(
            int(calendar.year()),
            unsigned(calendar.month()),
            unsigned(calendar.day())
        );
    }
};
} // namespace nanobind::detail

namespace pricer::bindings {

Side parse_side(const std::string& option_type) {
    if (option_type == "call") return Side::call;
    if (option_type == "put") return Side::put;

    throw InputError("option_type must be 'call' or 'put'");
}

namespace {

const char* option_type(const EuropeanOption& option) {
    return option.side == Side::call ? "call" : "put";
}

nb::tuple fields(const EuropeanOption& option) {
    return nb::make_tuple(
        option.strike,
        option.maturity,
        option_type(option),
        option.settlement
    );
}

nb::tuple fields(const MarketSnapshot& market) {
    return nb::make_tuple(
        market.rate,
        market.spot,
        market.forward,
        market.volatility,
        market.normal_volatility,
        market.as_of,
        market.currency,
        market.version
    );
}

template<class Value>
void bind_value_methods(nb::class_<Value>& binding, const char* representation) {
    binding
        .def("__repr__", [representation](const Value& value) {
            return nb::str(representation).format(*fields(value));
        })
        .def("__eq__", [](const Value& left, const Value& right) {
            return fields(left).equal(fields(right));
        }, nb::is_operator())
        .def("__hash__", [](const Value& value) {
            const auto hash_value = PyObject_Hash(fields(value).ptr());
            if (hash_value == -1) throw nb::python_error();
            return hash_value;
        });
}

} // namespace

void bind_domain(nb::module_& module) {
    PyDateTime_IMPORT;
    if (!PyDateTimeAPI) throw nb::python_error();

    nb::class_<EuropeanOption> option(module, "EuropeanOption");
    option
        .def(
            "__init__",
            [](
                EuropeanOption* self,
                double strike,
                Maturity maturity,
                const std::string& option_type,
                std::optional<Maturity> settlement
            ) {
                new (self) EuropeanOption{
                    .strike = strike,
                    .maturity = maturity,
                    .side = parse_side(option_type),
                    .settlement = settlement
                };
            },
            "strike"_a,
            "maturity"_a,
            "option_type"_a = "call",
            "settlement"_a = nb::none()
        )
        .def_ro("strike", &EuropeanOption::strike)
        .def_ro("maturity", &EuropeanOption::maturity)
        .def_prop_ro("option_type", &option_type)
        .def_ro("settlement", &EuropeanOption::settlement);

    bind_value_methods(option, "EuropeanOption(strike={!r}, maturity={!r}, "
                               "option_type={!r}, settlement={!r})");

    nb::class_<MarketSnapshot> market(module, "MarketSnapshot");
    market
        .def(
            "__init__",
            [](
                MarketSnapshot* self,
                double rate,
                std::optional<double> spot,
                std::optional<double> forward,
                std::optional<double> volatility,
                std::optional<double> normal_volatility,
                std::optional<Date> as_of,
                const std::string& currency,
                std::uint64_t version
            ) {
                new (self) MarketSnapshot{
                    .rate = rate,
                    .spot = spot,
                    .forward = forward,
                    .volatility = volatility,
                    .normal_volatility = normal_volatility,
                    .as_of = as_of,
                    .currency = currency,
                    .version = version
                };
            },
            nb::kw_only(),
            "rate"_a,
            "spot"_a = nb::none(),
            "forward"_a = nb::none(),
            "volatility"_a = nb::none(),
            "normal_volatility"_a = nb::none(),
            "as_of"_a = nb::none(),
            "currency"_a = "USD",
            "version"_a = 0
        )
        .def_ro("rate", &MarketSnapshot::rate)
        .def_ro("spot", &MarketSnapshot::spot)
        .def_ro("forward", &MarketSnapshot::forward)
        .def_ro("volatility", &MarketSnapshot::volatility)
        .def_ro("normal_volatility", &MarketSnapshot::normal_volatility)
        .def_ro("as_of", &MarketSnapshot::as_of)
        .def_ro("currency", &MarketSnapshot::currency)
        .def_ro("version", &MarketSnapshot::version)
        .def("years", &MarketSnapshot::years, "term"_a);

    bind_value_methods(market, "MarketSnapshot(rate={!r}, spot={!r}, forward={!r}, "
                               "volatility={!r}, normal_volatility={!r}, as_of={!r}, "
                               "currency={!r}, version={!r})");
}

} // namespace pricer::bindings
