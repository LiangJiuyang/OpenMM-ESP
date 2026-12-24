cmake_minimum_required(VERSION 3.24)
project(OpenMMEsp LANGUAGES CXX)

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    message(FATAL_ERROR "openmm-esp requires Linux x86-64 and CUDA 12")
endif()

find_package(Python 3.11 REQUIRED COMPONENTS Interpreter Development.Module NumPy)
find_package(SWIG 4.4.1 EXACT REQUIRED)
find_package(CUDAToolkit 12 REQUIRED)
if(NOT CUDAToolkit_VERSION_MAJOR EQUAL 12)
    message(FATAL_ERROR "The OpenMM 8.5.0 CUDA 12 wheels require a CUDA 12 SDK")
endif()

execute_process(
    COMMAND "${Python_EXECUTABLE}" -c
        "from importlib.metadata import version; from pathlib import Path; from openmm.version import openmm_library_path; assert version('openmm') == version('openmm-cuda-12') == '8.5.0', 'Install openmm[cuda12]==8.5.0'; print(Path(openmm_library_path).resolve().parent)"
    OUTPUT_VARIABLE OPENMM_SDK
    OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY
)
foreach(required
        include/openmm/cuda/CudaContext.h
        include/swig/OpenMMSwigHeaders.i
        lib/libOpenMM.so
        lib/libOpenMMAmoeba.so
        lib/plugins/libOpenMMCUDA.so)
    if(NOT EXISTS "${OPENMM_SDK}/${required}")
        message(FATAL_ERROR "Missing ${required} in the OpenMM wheel SDK at ${OPENMM_SDK}")
    endif()
endforeach()
message(STATUS "Using stock OpenMM SDK: ${OPENMM_SDK}")

get_filename_component(ESP_SOURCE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
set(ESP_AMOEBA_SOURCE "${ESP_SOURCE_ROOT}/plugins/amoeba")
set(ESP_GENERATED "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(GLOB_RECURSE ESP_SOURCE_INPUTS CONFIGURE_DEPENDS
    "${ESP_AMOEBA_SOURCE}/openmmapi/*"
    "${ESP_AMOEBA_SOURCE}/serialization/*"
    "${ESP_AMOEBA_SOURCE}/platforms/common/src/*"
    "${ESP_AMOEBA_SOURCE}/platforms/cuda/src/*")
set(ESP_C3_COEFFICIENTS "${ESP_SOURCE_ROOT}/tools/esp/hippo_c3/coefficients")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${ESP_C3_COEFFICIENTS}/coulomb-P7.txt"
    "${ESP_C3_COEFFICIENTS}/coulomb-P7.json"
    "${ESP_C3_COEFFICIENTS}/dispersion-P5.txt"
    "${ESP_C3_COEFFICIENTS}/dispersion-P5.json"
    "${ESP_C3_COEFFICIENTS}/manifest.json"
    ${ESP_SOURCE_INPUTS}
    "${ESP_SOURCE_ROOT}/platforms/common/src/kernels/pme.cc"
    "${ESP_SOURCE_ROOT}/platforms/common/include/openmm/common/GridBricks.h"
    "${ESP_SOURCE_ROOT}/platforms/common/include/openmm/common/GridConvolution.h"
    "${ESP_SOURCE_ROOT}/platforms/common/src/GridBricks.cpp"
    "${ESP_SOURCE_ROOT}/platforms/common/src/GridConvolution.cpp"
    "${ESP_SOURCE_ROOT}/platforms/cuda/src/kernels/gridBricks.cu"
    "${ESP_SOURCE_ROOT}/platforms/cuda/src/kernels/gridConvolution.cu"
    "${ESP_SOURCE_ROOT}/platforms/cuda/src/kernels/scalarBricks.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/prepare_sources.py")
execute_process(
    COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/prepare_sources.py"
        "${ESP_SOURCE_ROOT}" "${ESP_GENERATED}"
    COMMAND_ERROR_IS_FATAL ANY)

set(ESP_SWIG_WRAPPER "${ESP_GENERATED}/esp_native_wrap.cpp")
set(ESP_SWIG_PYTHON "${ESP_GENERATED}/esp_native.py")
add_custom_command(OUTPUT "${ESP_SWIG_WRAPPER}" "${ESP_SWIG_PYTHON}"
    COMMAND "${SWIG_EXECUTABLE}" -c++ -python
        "-I${OPENMM_SDK}/include" "-I${ESP_GENERATED}/include"
        "-I${CMAKE_CURRENT_SOURCE_DIR}/src" -outdir "${ESP_GENERATED}"
        -o "${ESP_SWIG_WRAPPER}" "${CMAKE_CURRENT_SOURCE_DIR}/python/esp_native.i"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/python/esp_native.i"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/EspPlugin.h"
        "${ESP_GENERATED}/include/openmm/AmoebaEspForce.h"
        "${ESP_GENERATED}/include/openmm/HippoEspForce.h"
    VERBATIM)

file(GLOB ESP_GENERATED_SOURCES "${ESP_GENERATED}/src/*.cpp")
Python_add_library(_esp_native MODULE WITH_SOABI
    ${ESP_GENERATED_SOURCES} "${ESP_SWIG_WRAPPER}" src/EspPlugin.cpp)
target_compile_features(_esp_native PRIVATE cxx_std_17)
target_compile_definitions(_esp_native PRIVATE OPENMM_ESP_STANDALONE)
target_include_directories(_esp_native PRIVATE
    "${ESP_GENERATED}/include"
    "${OPENMM_SDK}/include"
    "${OPENMM_SDK}/include/openmm/cuda"
    "${OPENMM_SDK}/include/openmm/reference"
    "${ESP_SOURCE_ROOT}/libraries/jama/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(_esp_native PRIVATE
    Python::NumPy
    "${OPENMM_SDK}/lib/libOpenMM.so"
    "${OPENMM_SDK}/lib/libOpenMMAmoeba.so"
    "${OPENMM_SDK}/lib/plugins/libOpenMMCUDA.so"
    CUDA::cuda_driver)
set_target_properties(_esp_native PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN YES
    INSTALL_RPATH "$ORIGIN/../OpenMM.libs/lib;$ORIGIN/../OpenMM.libs/lib/plugins")

install(TARGETS _esp_native LIBRARY DESTINATION openmmesp)
install(FILES "${ESP_SWIG_PYTHON}" DESTINATION openmmesp)
# Reuse the integrated factory and exact resources; keep one implementation.
install(FILES "${ESP_SOURCE_ROOT}/wrappers/python/openmm/app/hippopresets.py"
    DESTINATION openmmesp RENAME presets.py)
install(DIRECTORY "${ESP_SOURCE_ROOT}/wrappers/python/openmm/app/hippo_esp_presets/"
    DESTINATION openmmesp/hippo_esp_presets)

install(DIRECTORY "${ESP_GENERATED}/hippo_c3_coefficients/" DESTINATION openmmesp/hippo_c3_coefficients)

option(OPENMM_ESP_BUILD_TESTS "Build the CUDA buffer regression" OFF)
if(OPENMM_ESP_BUILD_TESTS)
    enable_testing()
    add_executable(TestEspCudaBuffers tests/TestCudaBuffers.cpp)
    target_compile_features(TestEspCudaBuffers PRIVATE cxx_std_17)
    target_include_directories(TestEspCudaBuffers PRIVATE
        "${OPENMM_SDK}/include" "${OPENMM_SDK}/include/openmm/cuda"
        "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(TestEspCudaBuffers PRIVATE
        "${OPENMM_SDK}/lib/libOpenMM.so"
        "${OPENMM_SDK}/lib/plugins/libOpenMMCUDA.so"
        CUDA::cuda_driver)
    add_test(NAME EspCudaBuffers COMMAND TestEspCudaBuffers)
endif()
