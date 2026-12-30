#pragma once

#include <cmath>
#include <numbers>

namespace pricer::numerics {

struct Dual {
    double value;
    double derivative = 0;
};

constexpr Dual operator+(Dual a, Dual b) {
    return {
        .value = a.value + b.value,
        .derivative = a.derivative + b.derivative
    };
}

constexpr Dual operator-(Dual a, Dual b) {
    return {
        .value = a.value - b.value,
        .derivative = a.derivative - b.derivative
    };
}

constexpr Dual operator*(Dual a, Dual b) {
    return {
        .value = a.value * b.value,
        .derivative = a.derivative * b.value + a.value * b.derivative
    };
}

constexpr Dual operator/(Dual a, Dual b) {
    const double ratio = a.value / b.value;
    return {
        .value = ratio,
        .derivative = (a.derivative - ratio * b.derivative) / b.value
    };
}

inline Dual exp(Dual x) {
    const double value = std::exp(x.value);
    return {
        .value = value,
        .derivative = value * x.derivative
    };
}

inline Dual log(Dual x) {
    return {
        .value = std::log(x.value),
        .derivative = x.derivative / x.value
    };
}

inline Dual sqrt(Dual x) {
    const double value = std::sqrt(x.value);
    return {
        .value = value,
        .derivative = 0.5 * x.derivative / value
    };
}

inline Dual normal_density(Dual x) {
    const double density = std::exp(-0.5 * x.value * x.value)
        / std::sqrt(2 * std::numbers::pi);
    return {
        .value = density,
        .derivative = -x.value * density * x.derivative
    };
}

inline Dual normal_cdf(Dual x) {
    return {
        .value = 0.5 * std::erfc(-x.value / std::numbers::sqrt2),
        .derivative = normal_density(x).value * x.derivative
    };
}

} // namespace pricer::numerics
