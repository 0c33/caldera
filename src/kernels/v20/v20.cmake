# src/kernels/v20/v20.cmake - the kernels written for gfx906 (Vega 20) alone (BASALT_V20, cmake/target_arch.cmake). Their inner loops are
# inline assembly that two scripts write into the build tree.
if(NOT BASALT_V20)
  return()
endif()
find_package(Python3 COMPONENTS Interpreter REQUIRED)
set(_v20_src ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/v20)
set(_v20_bin ${CMAKE_CURRENT_BINARY_DIR}/v20)
file(MAKE_DIRECTORY ${_v20_bin})
foreach(_n nvfp4 attn)
  add_custom_command(OUTPUT ${_v20_bin}/${_n}_v20_asm.inc COMMAND ${Python3_EXECUTABLE} ${_v20_src}/gen_${_n}_v20.py ${_v20_bin}/${_n}_v20_asm.inc
                     DEPENDS ${_v20_src}/gen_${_n}_v20.py)
endforeach()
add_custom_target(basalt_v20_asm DEPENDS ${_v20_bin}/nvfp4_v20_asm.inc ${_v20_bin}/attn_v20_asm.inc)
# Adds `source` to `target`; `loops`: nvfp4 or attn, the header and the generated loops it includes
function(basalt_v20_source target source loops)
  basalt_mark_hip_sources(${source})
  set_property(SOURCE ${source} APPEND PROPERTY OBJECT_DEPENDS "${_v20_bin}/${loops}_v20_asm.inc;${_v20_src}/${loops}_v20.cuh")
  target_sources(${target} PRIVATE ${source})
  target_include_directories(${target} PRIVATE ${_v20_bin} ${CMAKE_CURRENT_SOURCE_DIR}/src)
  add_dependencies(${target} basalt_v20_asm)
endfunction()
