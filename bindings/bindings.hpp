#pragma once

#include <nanobind/nanobind.h>
#include <pricer/application/engine.hpp>

namespace pricer::bindings {

void bind_domain(nanobind::module_& module);
void bind_engine(nanobind::module_& module);
Side parse_side(const std::string& option_type);

} // namespace pricer::bindings
