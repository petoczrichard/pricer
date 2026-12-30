cmake_minimum_required(VERSION 3.20)
project(pricer VERSION 0.2.0 LANGUAGES CXX)

option(PRICER_BUILD_PYTHON "Build the nanobind module" OFF)
option(PRICER_BUILD_EXAMPLES "Build the native pricing example" OFF)
option(PRICER_BUILD_TESTS "Build native pricing tests" OFF)
option(PRICER_ENABLE_OPENMP "Use OpenMP when available" ON)

add_library(pricer_domain INTERFACE)
target_include_directories(pricer_domain INTERFACE cpp/include)
target_compile_features(pricer_domain INTERFACE cxx_std_23)

add_library(pricer_valuation STATIC
    cpp/src/valuation/european.cpp
    cpp/src/valuation/risk.cpp
    cpp/src/valuation/implied_volatility.cpp
)
target_link_libraries(pricer_valuation PUBLIC pricer_domain)

target_compile_definitions(pricer_valuation PRIVATE
    "PRICER_COMPILER=\"${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}\""
)

if(MSVC)
    target_compile_options(pricer_valuation PRIVATE /fp:precise)
elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(pricer_valuation PRIVATE -fno-fast-math -ffp-contract=off)
endif()

if(PRICER_ENABLE_OPENMP)
    find_package(OpenMP QUIET COMPONENTS CXX)

    if(OpenMP_CXX_FOUND)
        target_link_libraries(pricer_valuation PRIVATE OpenMP::OpenMP_CXX)
    endif()
endif()

add_library(pricer STATIC cpp/src/application/engine.cpp)
add_library(pricer::pricer ALIAS pricer)
target_link_libraries(pricer PUBLIC pricer_domain PRIVATE pricer_valuation)
set_target_properties(pricer pricer_valuation PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(PRICER_BUILD_EXAMPLES)
    add_executable(gas_hedge cpp/examples/gas_hedge.cpp)
    target_link_libraries(gas_hedge PRIVATE pricer::pricer)

    add_executable(european cpp/examples/european.cpp)
    target_link_libraries(european PRIVATE pricer::pricer)
endif()

if(PRICER_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

if(PRICER_BUILD_PYTHON)
    find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
    find_package(nanobind CONFIG REQUIRED)

    if(nanobind_VERSION VERSION_LESS "2.9.2")
        message(FATAL_ERROR "nanobind >= 2.9.2 is required.")
    endif()

    nanobind_add_module(_native
        bindings/module.cpp
        bindings/domain.cpp
        bindings/engine.cpp
        bindings/risk.cpp
    )

    target_link_libraries(_native PRIVATE pricer::pricer)

    set(python_root "${CMAKE_CURRENT_BINARY_DIR}/python/$<CONFIG>")
    set_target_properties(_native PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${python_root}/pricer"
        RUNTIME_OUTPUT_DIRECTORY "${python_root}/pricer"
    )

    file(GENERATE
        OUTPUT "${python_root}/pricer/__init__.py"
        INPUT "${CMAKE_CURRENT_SOURCE_DIR}/bindings/python/__init__.py"
    )

    install(TARGETS _native
        LIBRARY DESTINATION pricer
        RUNTIME DESTINATION pricer
    )
    install(FILES bindings/python/__init__.py DESTINATION pricer)

    add_subdirectory(stubs)
endif()
