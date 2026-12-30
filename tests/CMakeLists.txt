find_package(Catch2 3 QUIET)

if(NOT Catch2_FOUND)
    include(FetchContent)

    FetchContent_Declare(Catch2
        URL https://codeload.github.com/catchorg/Catch2/tar.gz/refs/tags/v3.8.1
        URL_HASH SHA256=18b3f70ac80fccc340d8c6ff0f339b2ae64944782f8d2fca2bd705cf47cadb79
    )

    FetchContent_MakeAvailable(Catch2)
    list(APPEND CMAKE_MODULE_PATH "${catch2_SOURCE_DIR}/extras")
endif()

add_executable(pricer_tests
    cpp/domain/european.cpp
    cpp/domain/market.cpp
    cpp/simulation/moments.cpp
    cpp/simulation/philox.cpp
    cpp/valuation/black_scholes.cpp
    cpp/valuation/black76.cpp
    cpp/valuation/bachelier.cpp
    cpp/valuation/monte_carlo.cpp
    cpp/application/engine.cpp
    cpp/application/parallel.cpp
    cpp/application/risk.cpp
)

target_link_libraries(pricer_tests PRIVATE pricer::pricer Catch2::Catch2WithMain)

include(Catch)
catch_discover_tests(pricer_tests)
