#pragma once

#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <utility>

namespace pricer::simulation {

// Philox4x32-10. Each counter produces two independent terminal normals.
// Counter lanes 2 and 3 reserve a stream purpose and a time/factor coordinate.
inline std::pair<double, double> normals(
    std::uint64_t seed,
    std::uint64_t pair_index,
    std::uint32_t stream = 1
) {
    using Word = std::uint32_t;
    using WideWord = std::uint64_t;

    std::array<Word, 4> counter{
        Word(pair_index),
        Word(pair_index >> 32),
        stream,
        0
    };
    Word low_key = Word(seed), high_key = Word(seed >> 32);

    for (int round = 0; round < 10; ++round) {
        const WideWord lane0_product = WideWord{0xD2511F53} * counter[0];
        const WideWord lane2_product = WideWord{0xCD9E8D57} * counter[2];

        counter = {
            Word(lane2_product >> 32) ^ counter[1] ^ low_key,
            Word(lane2_product),
            Word(lane0_product >> 32) ^ counter[3] ^ high_key,
            Word(lane0_product)
        };

        low_key += 0x9E3779B9u;
        high_key += 0xBB67AE85u;
    }

    const auto unit_uniform = [](Word high_bits, Word low_bits) {
        // Midpoints of 2^52 bins avoid both endpoints.
        return (
            static_cast<double>((WideWord{high_bits} << 20) | (low_bits >> 12)) + 0.5
        ) * 0x1p-52;
    };

    const double radius = std::sqrt(-2.0 * std::log(unit_uniform(counter[0], counter[1])));
    const double angle = 2.0 * std::numbers::pi * unit_uniform(counter[2], counter[3]);

    return {radius * std::cos(angle), radius * std::sin(angle)};
}

// Centered online co-moment for an estimator and a zero-mean control.
struct Covariance {
    std::uint64_t count = 0;
    double mean = 0;
    double control_mean = 0;
    double control_m2 = 0;
    double co_moment = 0;

    void add(double value, double control) {
        const double change = value - mean;
        const double control_change = control - control_mean;
        const double n = static_cast<double>(++count);
        mean += change / n;
        control_mean += control_change / n;

        co_moment += change * (control - control_mean);
        control_m2 += control_change * (control - control_mean);
    }

    void merge(const Covariance& other) {
        if (other.count == 0) return;
        if (count == 0) {
            *this = other;
            return;
        }

        const double weight = static_cast<double>(other.count) / (count + other.count);
        const double change = other.mean - mean;
        const double control_change = other.control_mean - control_mean;

        co_moment += other.co_moment + change * control_change * count * weight;
        control_m2 += other.control_m2 + control_change * control_change * count * weight;
        mean += change * weight;
        control_mean += control_change * weight;
        count += other.count;
    }

    double coefficient() const {
        return control_m2 > 0 ? co_moment / control_m2 : 0;
    }
};

struct Moments {
    std::uint64_t count = 0;
    double mean = 0;
    double m2 = 0;

    void add(double value) {
        const double delta = value - mean;
        mean += delta / static_cast<double>(++count);
        m2 += delta * (value - mean);
    }

    void merge(const Moments& other) {
        if (other.count == 0) return;
        if (count == 0) {
            *this = other;
            return;
        }

        const double delta = other.mean - mean;
        const double other_weight = static_cast<double>(other.count) / (count + other.count);

        m2 += other.m2 + delta * delta * count * other_weight;
        mean += delta * other_weight;
        count += other.count;
    }

    double standard_error() const {
        assert(count >= 2);
        return std::sqrt(m2 / (count - 1) / count);
    }
};

} // namespace pricer::simulation
