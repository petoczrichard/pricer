#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <variant>

namespace pricer {

struct InputError : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};

struct Unsupported : InputError {
    using InputError::InputError;
};

struct NumericalError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

enum class Side { call, put };
enum class Model { black_scholes, black76, bachelier };

using Date = std::chrono::sys_days;
using Maturity = std::variant<double, Date>; // ACT/365F years or an absolute date

struct VanillaPayoff {
    double strike;
    double sign;

    constexpr double operator()(double underlying) const noexcept {
        return std::max(sign * (underlying - strike), 0.0);
    }
};

struct EuropeanOption {
    double strike;
    Maturity maturity;
    Side side = Side::call;
    std::optional<Maturity> settlement = std::nullopt;

    double payoff(double underlying) const noexcept {
        return VanillaPayoff{
            .strike = strike,
            .sign = side == Side::call ? 1.0 : -1.0
        }(underlying);
    }
};

// One underlying, one currency, continuously compounded flat rate.
struct MarketSnapshot {
    const double rate;
    const std::optional<double> spot = {};
    const std::optional<double> forward = {};
    const std::optional<double> volatility = {};        // annualized relative volatility
    const std::optional<double> normal_volatility = {}; // price units per sqrt(year)
    const std::optional<Date> as_of = {};
    const std::string currency = "USD";
    const std::uint64_t version = 0;

    double years(const Maturity& term) const {
        if (auto year_fraction = std::get_if<double>(&term))
            return *year_fraction;

        if (!as_of)
            throw InputError("as_of is required for dated contracts");

        return (std::get<Date>(term) - *as_of).count() / 365.0;
    }
};

} // namespace pricer
