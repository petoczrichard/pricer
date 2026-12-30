set(stub_package "${CMAKE_CURRENT_BINARY_DIR}/pricer")
file(MAKE_DIRECTORY "${stub_package}")

nanobind_add_stub(pricer_stubs
    # Import the built extension directly so editable pricer installs
    # cannot redirect stub generation to an older package.
    MODULE _native
    PYTHON_PATH "${python_root}/pricer"
    DEPENDS _native
    OUTPUT "${stub_package}/_native.pyi"
    MARKER_FILE "${stub_package}/py.typed"
)

install(FILES
    "${stub_package}/_native.pyi"
    "${stub_package}/py.typed"
    DESTINATION pricer
)
