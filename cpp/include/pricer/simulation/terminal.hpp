#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <utility>

namespace pricer::simulation {

// Philox4x32-10. Each counter produces two independent terminal normals.
// Counter lanes 2 and 3 reserve a stream purpose and a time/factor coordinate.
inline std::pair<double, double> normals(std::uint64_t seed, std::uint64_t pair_index) {
    using Word = std::uint32_t;
    using Wide = std::uint64_t;
    std::array<Word, 4> c{Word(pair_index), Word(pair_index >> 32), 1, 0};
    Word k0 = Word(seed), k1 = Word(seed >> 32);
    for (int round = 0; round < 10; ++round) {
        const Wide a = Wide{0xD2511F53} * c[0];
        const Wide b = Wide{0xCD9E8D57} * c[2];
        c = {Word(b >> 32) ^ c[1] ^ k0, Word(b),
             Word(a >> 32) ^ c[3] ^ k1, Word(a)};
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    const auto uniform = [](Word hi, Word lo) {
        // Midpoints of 2^52 bins avoid both endpoints.
        return (static_cast<double>((Wide{hi} << 20) | (lo >> 12)) + 0.5) * 0x1p-52;
    };
    const double radius = std::sqrt(-2.0 * std::log(uniform(c[0], c[1])));
    const double theta = 2.0 * std::numbers::pi * uniform(c[2], c[3]);
    return {radius * std::cos(theta), radius * std::sin(theta)};
}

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
        const double delta = other.mean - mean;
        const double weight = static_cast<double>(other.count) / (count + other.count);
        m2 += other.m2 + delta * delta * count * weight;
        mean += delta * weight;
        count += other.count;
    }

    double standard_error() const {
        return std::sqrt(m2 / (count - 1) / count);
    }
};

} // namespace pricer::simulation
