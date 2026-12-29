#include <catch2/catch_test_macros.hpp>
#include <pricer/simulation/terminal.hpp>

using pricer::simulation::Moments;

TEST_CASE(
    "Empty merges preserve large constant samples",
    "[simulation]"
) {
    Moments empty, large;

    empty.merge({});
    CHECK(empty.count == 0);
    CHECK(empty.mean == 0);
    CHECK(empty.m2 == 0);

    large.add(1e200);
    large.add(1e200);
    empty.merge(large);
    empty.merge({});

    CHECK(empty.count == 2);
    CHECK(empty.mean == 1e200);
    CHECK(empty.standard_error() == 0);
}

TEST_CASE(
    "Merging uneven groups preserves pooled variance",
    "[simulation]"
) {
    Moments first, second;

    first.add(1);
    for (double value : {2., 3., 4.})
        second.add(value);

    first.merge(second);

    CHECK(first.count == 4);
    CHECK(first.mean == 2.5);
    CHECK(first.m2 == 5);
    CHECK(std::abs(first.standard_error() - std::sqrt(5. / 12)) < 1e-14);
}
