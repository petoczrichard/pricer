#include <catch2/catch_test_macros.hpp>
#include <pricer/simulation/terminal.hpp>

using pricer::simulation::normals;

TEST_CASE(
    "Philox and Box-Muller replay the recorded stream",
    "[simulation]"
) {
    const auto [z0, z1] = normals(42, 0);

    CHECK(std::abs(z0 - 0.34103153577061374) < 1e-14);
    CHECK(std::abs(z1 - 3.013686017239504) < 1e-14);

    CHECK(normals(42, 0) != normals(42, 1));
    CHECK(normals(42, 0) != normals(42, 1ULL << 32));
    CHECK(normals(42, 0) != normals(42 + (1ULL << 32), 0));
}
