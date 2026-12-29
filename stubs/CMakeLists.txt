set(stub_package "${CMAKE_CURRENT_BINARY_DIR}/pricer")
file(MAKE_DIRECTORY "${stub_package}")

nanobind_add_stub(pricer_stubs
    MODULE pricer._native
    PYTHON_PATH "${python_root}"
    DEPENDS _native
    OUTPUT "${stub_package}/_native.pyi"
    MARKER_FILE "${stub_package}/py.typed"
)

install(FILES
    "${stub_package}/_native.pyi"
    "${stub_package}/py.typed"
    DESTINATION pricer
)
