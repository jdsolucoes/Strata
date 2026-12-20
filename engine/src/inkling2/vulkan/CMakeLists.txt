# engine/src/inkling2/vulkan/CMakeLists.txt - Linux Vulkan 1.2 compute backend plugin for strata-inkling
# MIT License - Copyright (c) 2026 Strata contributors

find_package(Vulkan REQUIRED)
find_program(STRATA_VK_GLSLC NAMES glslc REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)

set(_ink_eng_root "${CMAKE_CURRENT_SOURCE_DIR}/../../..")
set(_vk_shader_dir "${CMAKE_CURRENT_SOURCE_DIR}/shaders")
set(_vk_spv_dir "${CMAKE_CURRENT_BINARY_DIR}/spv")
set(_vk_gen_hdr "${CMAKE_CURRENT_BINARY_DIR}/ink_vk_shaders.h")

file(GLOB _vk_comp_shaders CONFIGURE_DEPENDS "${_vk_shader_dir}/*.comp")
file(GLOB _vk_glsl_headers CONFIGURE_DEPENDS "${_vk_shader_dir}/*.glsl")

add_custom_command(
  OUTPUT "${_vk_gen_hdr}"
  COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/compile_shaders.py"
          --glslc "${STRATA_VK_GLSLC}"
          --shader-dir "${_vk_shader_dir}"
          --spv-dir "${_vk_spv_dir}"
          --out "${_vk_gen_hdr}"
  DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/compile_shaders.py"
    ${_vk_comp_shaders}
    ${_vk_glsl_headers}
  COMMENT "Compiling and embedding Inkling-2-Mini Vulkan SPIR-V shaders"
)

add_library(strata_inkling_vulkan STATIC
  "${CMAKE_CURRENT_SOURCE_DIR}/ink_vk_backend.cpp"
  "${_vk_gen_hdr}"
)
target_include_directories(strata_inkling_vulkan PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${CMAKE_CURRENT_BINARY_DIR}"
  "${_ink_eng_root}/include"
  "${_ink_eng_root}/src/inkling2"
)
target_compile_options(strata_inkling_vulkan PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter)
target_link_libraries(strata_inkling_vulkan PUBLIC strata_inkling_core Vulkan::Vulkan)

target_compile_definitions(strata_inkling_core PUBLIC INKLING_ENABLE_VULKAN=1)
target_link_libraries(strata-inkling PRIVATE strata_inkling_vulkan)

# Standalone GPU kernel parity & selfcheck test (no model file required)
add_executable(ink_vk_test
  "${CMAKE_CURRENT_SOURCE_DIR}/ink_vk_test.cpp"
)
target_include_directories(ink_vk_test PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${CMAKE_CURRENT_BINARY_DIR}"
  "${_ink_eng_root}/include"
  "${_ink_eng_root}/src/inkling2"
)
target_compile_options(ink_vk_test PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter)
target_link_libraries(ink_vk_test PRIVATE strata_inkling_vulkan strata_inkling_core Vulkan::Vulkan)

if(STRATA_BUILD_TESTS)
  add_test(NAME ink_vk_test COMMAND ink_vk_test)
  set_tests_properties(ink_vk_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
endif()
