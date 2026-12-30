#pragma once

#include <cmath>
#include <numeric>
#include <utility>

namespace pricer::numerics {

struct Evaluation {
    double residual;
    double derivative;
};

enum class RootMethod { safeguarded_newton, bisection, newton, brent_dekker };
enum class RootStatus { converged, iterations, stagnation, nonfinite };

struct Root {
    RootStatus status;
    double x;
    Evaluation evaluation;
    double width;
    int iterations;
};

struct Endpoint {
    double x;
    Evaluation value;
};

// Use inverse quadratic interpolation for distinct ordinates and secant
// interpolation otherwise. The caller safeguards the candidate.
inline double interpolate(Endpoint a, Endpoint b, Endpoint c) {
    const double fa = a.value.residual;
    const double fb = b.value.residual;
    const double fc = c.value.residual;

    if (fa == fc || fb == fc)
        return b.x - (b.x - a.x) * (fb / (fb - fa));

    return a.x * (fb / (fb - fa)) * (fc / (fc - fa))
         + b.x * (fa / (fa - fb)) * (fc / (fc - fb))
         + c.x * (fa / (fa - fc)) * (fb / (fb - fc));
}

// Newton uses the supplied starting point directly. The domain limits
// only constrain valid evaluations and do not imply a sign bracket.
template<class Function>
Root newton(
    Function evaluate,
    Endpoint start,
    double minimum,
    double maximum,
    double residual_tolerance,
    double x_tolerance,
    int limit
) {
    Root result{
        .status = RootStatus::stagnation,
        .x = start.x,
        .evaluation = start.value,
        .width = 0,
        .iterations = 0
    };

    for (;;) {
        const auto [residual, slope] = result.evaluation;
        if (!std::isfinite(residual)) {
            result.status = RootStatus::nonfinite;
            return result;
        }

        const bool usable = std::isfinite(slope) && slope != 0;
        if (residual == 0 || (usable && std::abs(residual) <= residual_tolerance &&
            std::abs(residual / slope) <= x_tolerance)) {
            result.status = RootStatus::converged;
            return result;
        }
        if (result.iterations >= limit) {
            result.status = RootStatus::iterations;
            return result;
        }
        if (!usable) return result;

        const double next = result.x - residual / slope;
        if (next == result.x || next <= minimum || next > maximum)
            return result;

        result.x = next;
        result.evaluation = evaluate(next);
        ++result.iterations;
    }
}

// Increasing function with a nonpositive lower and nonnegative upper
// residual. Both endpoint evaluations are supplied by the caller.
template<class Function>
Root solve_increasing(
    Function evaluate,
    Endpoint a,
    Endpoint b,
    double residual_tolerance,
    double x_tolerance,
    int limit,
    RootMethod method
) {
    const bool brent = method == RootMethod::brent_dekker;
    const auto prefer_smaller_residual = [&] {
        if (brent && std::abs(a.value.residual) < std::abs(b.value.residual))
            std::swap(a, b);
    };
    prefer_smaller_residual();
    Endpoint c = a;
    double previous = c.x;
    bool bisected = true;
    int iterations = 0;
    const auto finish = [&](RootStatus status) {
        return Root{
            .status = status,
            .x = b.x,
            .evaluation = b.value,
            .width = std::abs(b.x - a.x),
            .iterations = iterations
        };
    };

    for (;;) {
        const double width = std::abs(b.x - a.x);
        const auto [residual, slope] = b.value;
        const bool usable = std::isfinite(slope) && slope > 0;
        const double correction = usable ? residual / slope : width;
        if (residual == 0 || (std::abs(residual) <= residual_tolerance &&
            (width <= x_tolerance || std::abs(correction) <= x_tolerance)))
            return finish(RootStatus::converged);

        if (iterations >= limit) return finish(RootStatus::iterations);

        const double midpoint = std::midpoint(a.x, b.x);
        double next = midpoint;
        if (brent) {
            const double trial = interpolate(a, b, c);
            const double edge = std::lerp(a.x, b.x, 0.25);
            const double history = bisected
                ? std::abs(b.x - c.x)
                : std::abs(c.x - previous);
            const bool inside = edge < b.x
                ? edge < trial && trial < b.x
                : b.x < trial && trial < edge;
            bisected = !inside || history <= x_tolerance ||
                std::abs(trial - b.x) >= 0.5 * history;
            if (!bisected) next = trial;
        } else if (method != RootMethod::bisection) {
            const double trial = b.x - correction;
            const bool interior = a.x < b.x
                ? a.x < trial && trial < b.x
                : b.x < trial && trial < a.x;
            if (usable && interior && std::abs(correction) <= 0.75 * width) {
                next = trial;
            }
        }

        if (next == a.x || next == b.x) return finish(RootStatus::stagnation);
        previous = c.x;
        c = b;
        const auto value = evaluate(next);
        ++iterations;
        if ((value.residual < 0) == (a.value.residual < 0)) a = b;
        b = Endpoint{
            .x = next,
            .value = value
        };
        if (!std::isfinite(value.residual)) return finish(RootStatus::nonfinite);
        prefer_smaller_residual();
    }
}

} // namespace pricer::numerics
