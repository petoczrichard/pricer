#include "bindings.hpp"
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;
using namespace nb::literals;

namespace pricer::bindings {
namespace {

struct StandardErrors {
    Columns<std::optional<double>> values;
};

void bind_solver(nb::module_& module) {
    nb::enum_<SolverMethod>(module, "SolverMethod")
        .value("safeguarded_newton", SolverMethod::safeguarded_newton)
        .value("bisection", SolverMethod::bisection)
        .value("newton", SolverMethod::newton)
        .value("brent_dekker", SolverMethod::brent_dekker);

    nb::enum_<SolverStatus>(module, "SolverStatus")
        .value("converged", SolverStatus::converged)
        .value("zero_volatility", SolverStatus::zero_volatility)
        .value("below_bound", SolverStatus::below_bound)
        .value("above_bound", SolverStatus::above_bound)
        .value("no_finite_root", SolverStatus::no_finite_root)
        .value("unidentifiable", SolverStatus::unidentifiable)
        .value("bracket_exhausted", SolverStatus::bracket_exhausted)
        .value("iteration_limit", SolverStatus::iteration_limit)
        .value("evaluation_limit", SolverStatus::evaluation_limit)
        .value("nonfinite", SolverStatus::nonfinite)
        .value("stagnation", SolverStatus::stagnation);

    constexpr SolverSettings defaults{};
    nb::class_<SolverSettings>(module, "SolverSettings")
        .def(
            "__init__",
            [](
                SolverSettings* self,
                double initial_guess,
                double max_volatility,
                double price_tolerance,
                double volatility_tolerance,
                int max_iterations,
                int max_evaluations,
                SolverMethod method
            ) {
                new (self) SolverSettings{
                    .initial_guess = initial_guess,
                    .max_volatility = max_volatility,
                    .price_tolerance = price_tolerance,
                    .volatility_tolerance = volatility_tolerance,
                    .max_iterations = max_iterations,
                    .max_evaluations = max_evaluations,
                    .method = method
                };
            },
            nb::kw_only(),
            "initial_guess"_a = defaults.initial_guess,
            "max_volatility"_a = defaults.max_volatility,
            "price_tolerance"_a = defaults.price_tolerance,
            "volatility_tolerance"_a = defaults.volatility_tolerance,
            "max_iterations"_a = defaults.max_iterations,
            "max_evaluations"_a = defaults.max_evaluations,
            "method"_a = defaults.method
        )
        .def_ro("method", &SolverSettings::method)
        .def_ro("initial_guess", &SolverSettings::initial_guess)
        .def_ro("max_volatility", &SolverSettings::max_volatility)
        .def_ro("price_tolerance", &SolverSettings::price_tolerance)
        .def_ro("volatility_tolerance", &SolverSettings::volatility_tolerance)
        .def_ro("max_iterations", &SolverSettings::max_iterations)
        .def_ro("max_evaluations", &SolverSettings::max_evaluations);

    nb::class_<SolverResult>(module, "SolverResult")
        .def_ro("status", &SolverResult::status)
        .def_ro("volatility", &SolverResult::volatility)
        .def_ro("residual", &SolverResult::residual)
        .def_ro("bracket_width", &SolverResult::bracket_width)
        .def_ro("iterations", &SolverResult::iterations)
        .def_ro("function_evaluations", &SolverResult::function_evaluations)
        .def_ro("poorly_conditioned", &SolverResult::poorly_conditioned)
        .def_prop_ro("converged", [](const SolverResult& result) {
            return result.volatility.has_value();
        });
}

} // namespace

const char* measure_name(Measure measure) {
    switch (measure) {
        case Measure::price: return "price";
        case Measure::delta: return "delta";
        case Measure::gamma: return "gamma";
        case Measure::vega: return "vega";
        case Measure::theta: return "theta";
        case Measure::rho: return "rho";
        case Measure::vanna: return "vanna";
        case Measure::volga: return "volga";
    }
    throw InputError("invalid measure");
}

void bind_risk_types(nb::module_& module) {
    bind_solver(module);
    nb::enum_<DifferenceScheme>(module, "DifferenceScheme")
        .value("central", DifferenceScheme::central)
        .value("richardson", DifferenceScheme::richardson);

    nb::enum_<Stencil>(module, "Stencil")
        .value("central", Stencil::central)
        .value("forward", Stencil::forward)
        .value("backward", Stencil::backward);

    nb::class_<DifferenceInfo>(module, "DifferenceInfo")
        .def_ro("step", &DifferenceInfo::step)
        .def_ro("stencil", &DifferenceInfo::stencil)
        .def_ro("volatility_step", &DifferenceInfo::volatility_step)
        .def_ro("volatility_stencil", &DifferenceInfo::volatility_stencil)
        .def_ro("extrapolated", &DifferenceInfo::extrapolated);

    nb::class_<FiniteDifference>(module, "FiniteDifference")
        .def(
            "__init__",
            [](
                FiniteDifference* self,
                double relative_step,
                double absolute_step,
                DifferenceScheme scheme,
                bool adaptive
            ) {
                new (self) FiniteDifference{
                    .relative_step = relative_step,
                    .absolute_step = absolute_step,
                    .scheme = scheme,
                    .adaptive = adaptive
                };
            },
            "relative_step"_a = FiniteDifference{}.relative_step,
            "absolute_step"_a = FiniteDifference{}.absolute_step,
            "scheme"_a = DifferenceScheme::central,
            "adaptive"_a = false
        )
        .def_ro("scheme", &FiniteDifference::scheme)
        .def_ro("adaptive", &FiniteDifference::adaptive)
        .def_ro("relative_step", &FiniteDifference::relative_step)
        .def_ro("absolute_step", &FiniteDifference::absolute_step);

    nb::class_<ExperimentalAD>(
        module,
        "ExperimentalAD",
        "Forward-mode first derivatives on smooth positive-time, positive-volatility inputs."
    )
        .def(nb::init<>());

    nb::class_<LikelihoodRatio>(module, "LikelihoodRatio")
        .def("__init__", [](LikelihoodRatio* self, MonteCarlo simulation) {
            new (self) LikelihoodRatio{.simulation = simulation};
        }, "simulation"_a = MonteCarlo{})
        .def_ro("simulation", &LikelihoodRatio::simulation);

    nb::class_<Pathwise>(module, "Pathwise")
        .def("__init__", [](Pathwise* self, MonteCarlo simulation) {
            new (self) Pathwise{.simulation = simulation};
        }, "simulation"_a = MonteCarlo{})
        .def_ro("simulation", &Pathwise::simulation);

    nb::class_<PairedBump>(module, "PairedBump")
        .def(
            "__init__",
            [](PairedBump* self, MonteCarlo simulation, FiniteDifference bumps) {
                new (self) PairedBump{
                    .simulation = simulation,
                    .bumps = bumps
                };
            },
            "simulation"_a = MonteCarlo{},
            "bumps"_a = FiniteDifference{}
        )
        .def_ro("simulation", &PairedBump::simulation)
        .def_ro("bumps", &PairedBump::bumps);

    nb::enum_<Measure> measures(module, "Measure");
    nb::class_<StandardErrors> errors(module, "StandardErrors");
    nb::class_<RiskResult> risk(module, "RiskResult");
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
        const auto* name = measure_name(measure);
        measures.value(name, measure);
        risk.def_prop_ro(name, [measure](const RiskResult& result) {
            return result[measure];
        });
        errors.def_prop_ro(name, [measure](const StandardErrors& result) {
            return result.values[index_of(measure)];
        });
    }

    risk
        .def_ro("currency", &RiskResult::currency)
        .def_ro("snapshot_version", &RiskResult::snapshot_version)
        .def_ro("model", &RiskResult::model)
        .def_ro("method", &RiskResult::method)
        .def_ro("observations", &RiskResult::observations)
        .def_ro("right_hand_vega", &RiskResult::right_hand_vega)
        .def_prop_ro("standard_errors", [](const RiskResult& result) {
            return StandardErrors{.values = result.standard_errors};
        })
        .def("unit", [](const RiskResult& result, Measure measure) {
            return risk_unit(result.model, measure);
        }, "measure"_a)
        .def("requested", [](const RiskResult& result, Measure measure) {
            return result.requested.at(index_of(measure));
        }, "measure"_a)
        .def("control_coefficient", [](const RiskResult& result, Measure measure) {
            return result.control_coefficients.at(index_of(measure));
        }, "measure"_a)
        .def("difference", [](const RiskResult& result, Measure measure) {
            return result.differences.at(index_of(measure));
        }, "measure"_a);
}

void bind_risk(nb::class_<PricingEngine>& engine) {
    engine.def(
        "greeks",
        [](
            const PricingEngine& self,
            const EuropeanOption& instrument,
            const MarketSnapshot& market,
            Model model,
            const RiskMethod& method,
            const Measures& requested
        ) {
            return self.greeks({
                .instrument = instrument,
                .market = market,
                .model = model,
                .method = method,
                .requested = requested
            });
        },
        "instrument"_a,
        "market"_a,
        "model"_a,
        "method"_a = Analytical{},
        "requested"_a = Measures{},
        nb::call_guard<nb::gil_scoped_release>(),
        "Raw spot or forward derivatives, vega per supplied volatility unit, "
        "annual theta and rho per unit rate. None indicates unavailable or omitted."
    );

    engine.def(
        "implied_volatility",
        [](
            const PricingEngine& self,
            const EuropeanOption& instrument,
            const MarketSnapshot& market,
            Model model,
            double target_price,
            SolverSettings solver
        ) {
            return self.implied_volatility({
                .instrument = instrument,
                .market = market,
                .model = model,
                .target_price = target_price,
                .solver = solver
            });
        },
        "instrument"_a,
        "market"_a,
        "model"_a,
        "target_price"_a,
        "solver"_a = SolverSettings{},
        nb::call_guard<nb::gil_scoped_release>(),
        "Invert a per-unit premium. Market volatility is ignored. Check status and conditioning."
    );
}

} // namespace pricer::bindings
