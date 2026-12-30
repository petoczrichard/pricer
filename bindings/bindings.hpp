#pragma once

#include <nanobind/nanobind.h>
#include <pricer/application/engine.hpp>

namespace pricer::bindings {

void bind_domain(nanobind::module_& module);
void bind_risk_types(nanobind::module_& module);
const char* measure_name(Measure measure);
void bind_risk(nanobind::class_<PricingEngine>& engine);
void bind_engine(nanobind::module_& module);
Side parse_side(const std::string& option_type);

} // namespace pricer::bindings
