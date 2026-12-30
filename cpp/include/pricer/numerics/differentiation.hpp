#pragma once

namespace pricer::numerics {

// direction is zero for centered samples or +/-1 for a one-sided stencil.
template<class Function>
double difference(
    Function evaluate,
    double base,
    double step,
    int direction,
    bool second
) {
    if (direction == 0) {
        const double up = evaluate(step);
        const double down = evaluate(-step);
        if (!second) return (up - down) / (2 * step);

        return ((up - base) + (down - base)) / step / step;
    }

    const double h = direction * step;
    const double first = evaluate(h) - base;
    const double twice = evaluate(2 * h) - base;
    if (!second) return (4 * first - twice) / (2 * h);

    const double triple = evaluate(3 * h) - base;
    return (-5 * first + 4 * twice - triple) / h / h;
}

} // namespace pricer::numerics
