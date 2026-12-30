#include <pricer/valuation/european.hpp>
#include "bindings.hpp"

namespace nb = nanobind;
using namespace nb::literals;
using namespace pricer;

NB_MODULE(_native, module) {
    nb::exception<InputError> input_error(module, "InputError", PyExc_ValueError);
    nb::exception<Unsupported>(module, "Unsupported", input_error.ptr());
    nb::exception<NumericalError>(module, "NumericalError", PyExc_ArithmeticError);

    nb::enum_<Side>(module, "Side")
        .value("CALL", Side::call)
        .value("PUT", Side::put);

    nb::enum_<Model>(module, "Model")
        .value("BLACK_SCHOLES", Model::black_scholes)
        .value("BLACK76", Model::black76)
        .value("BACHELIER", Model::bachelier);

    nb::class_<Analytical>(module, "Analytical").def(nb::init<>());

    nb::class_<MonteCarlo>(module, "MonteCarlo")
        .def(
            "__init__",
            [](
                MonteCarlo* self,
                std::uint64_t paths,
                std::uint64_t seed,
                bool antithetic,
                int threads,
                std::uint64_t control_pilot_paths
            ) {
                new (self) MonteCarlo{
                    .paths = paths,
                    .seed = seed,
                    .antithetic = antithetic,
                    .threads = threads,
                    .control_pilot_paths = control_pilot_paths
                };
            },
            "paths"_a = 100'000,
            "seed"_a = 42,
            "antithetic"_a = false,
            "threads"_a = 0,
            "control_pilot_paths"_a = 0
        )
        .def_ro("paths", &MonteCarlo::paths)
        .def_ro("seed", &MonteCarlo::seed)
        .def_ro("antithetic", &MonteCarlo::antithetic)
        .def_ro("threads", &MonteCarlo::threads)
        .def_ro("control_pilot_paths", &MonteCarlo::control_pilot_paths);

    module.def("BlackScholes", [] { return Model::black_scholes; });
    module.def("Black76", [] { return Model::black76; });
    module.def("Bachelier", [] { return Model::bachelier; });

    bindings::bind_domain(module);
    bindings::bind_engine(module);

    module.attr("has_openmp") = valuation::has_openmp();
    module.attr("block_size") = valuation::block_size;
    module.attr("rng") = valuation::rng;
    module.attr("compiler") = valuation::compiler();
    module.attr("floating_point_options") = valuation::floating_point_options();
}
