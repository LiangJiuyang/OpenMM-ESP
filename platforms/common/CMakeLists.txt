# Encode the kernel sources into a C++ class.

SET(KERNEL_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src")
SET(KERNEL_SOURCE_CLASS CommonKernelSources)
SET(KERNELS_CPP ${CMAKE_CURRENT_BINARY_DIR}/src/${KERNEL_SOURCE_CLASS}.cpp)
SET(KERNELS_H ${CMAKE_CURRENT_BINARY_DIR}/src/${KERNEL_SOURCE_CLASS}.h)
INCLUDE_DIRECTORIES(BEFORE ${CMAKE_CURRENT_BINARY_DIR}/src)
FILE(GLOB COMMON_KERNELS CONFIGURE_DEPENDS ${KERNEL_SOURCE_DIR}/kernels/*.cc)
ADD_CUSTOM_COMMAND(OUTPUT ${KERNELS_CPP} ${KERNELS_H}
    COMMAND ${CMAKE_COMMAND}
    ARGS -D KERNEL_SOURCE_DIR=${KERNEL_SOURCE_DIR} -D KERNELS_CPP=${KERNELS_CPP} -D KERNELS_H=${KERNELS_H} -D KERNEL_SOURCE_CLASS=${KERNEL_SOURCE_CLASS} -D KERNEL_FILE_EXTENSION=cc -P ${CMAKE_SOURCE_DIR}/cmake_modules/EncodeKernelFiles.cmake
    DEPENDS ${COMMON_KERNELS}
)
SET_SOURCE_FILES_PROPERTIES(${KERNELS_CPP} ${KERNELS_H} PROPERTIES GENERATED TRUE)
ADD_CUSTOM_TARGET(CommonKernels DEPENDS ${KERNELS_CPP} ${KERNELS_H})

# Install headers

FILE(GLOB CORE_HEADERS include/openmm/common/*.h ${KERNELS_H})
INSTALL_FILES(/include/openmm/common FILES ${CORE_HEADERS})

# Embed the fixed-charge fields from the released coefficient files.
# An installed CUDA platform does not need the source tree or environment variables.
set(c3_directory "${CMAKE_SOURCE_DIR}/tools/esp/hippo_c3/coefficients")
function(read_esp_fields payload prefix)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${payload}")
    foreach(field IN LISTS ARGN)
        file(STRINGS "${payload}" record REGEX "^${field} ")
        if(NOT record)
            message(FATAL_ERROR "Missing ESP coefficient field ${field} in ${payload}")
        endif()
        string(REGEX REPLACE "^${field} [0-9]+ " "" values "${record}")
        string(REPLACE " " ", " values "${values}")
        set(${prefix}_${field} "${values}" PARENT_SCOPE)
    endforeach()
endfunction()
read_esp_fields("${c3_directory}/coulomb-P7.txt" c3 spread far_h_cheb split_cheb)
read_esp_fields("${c3_directory}/dispersion-P5.txt" d6 h6_cheb fourier_values)
read_esp_fields("${CMAKE_SOURCE_DIR}/tools/esp/fixed_charge_c2.txt" c2 spread far_h_cheb split_cheb h6_cheb fourier_values)
read_esp_fields("${CMAKE_SOURCE_DIR}/tools/esp/fixed_charge_direct.txt" direct
                c2_alpha c2_charge c2_dispersion c2_pair_beta
                c2_charge_pair_gradient c2_charge_value_offset c2_charge_value_scale
                c2_dispersion_pair_gradient c2_dispersion_value_offset c2_dispersion_value_scale
                c3_alpha c3_charge c3_dispersion c3_pair_beta
                c3_charge_pair_gradient c3_charge_value_offset c3_charge_value_scale
                c3_dispersion_pair_gradient c3_dispersion_value_offset c3_dispersion_value_scale)
read_esp_fields("${CMAKE_SOURCE_DIR}/tools/esp/fixed_charge_p5.txt" p5 c2_window c3_window)
configure_file(src/FixedChargeEspData.h.in src/FixedChargeEspData.h @ONLY)
