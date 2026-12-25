cmake_minimum_required(VERSION 3.20)
project(pandora_dory_strata LANGUAGES CXX)

# Point these to the pinned Dory2 checkout and its shared-library build.
set(DORY_SOURCE "" CACHE PATH "Dory2-enabled llama.cpp source")
set(DORY_BUILD "" CACHE PATH "Dory2-enabled llama.cpp build")
if(NOT EXISTS "${DORY_SOURCE}/src/models/dory2.cpp")
    message(FATAL_ERROR "A Dory2-capable source checkout is required")
endif()
add_library(dory_strata SHARED dory_strata.cpp)
target_compile_features(dory_strata PRIVATE cxx_std_17)
target_include_directories(dory_strata PRIVATE "${DORY_SOURCE}/include" "${DORY_SOURCE}/ggml/include")
target_compile_definitions(dory_strata PRIVATE LLAMA_SHARED GGML_SHARED _CRT_SECURE_NO_WARNINGS)
if(WIN32)
    target_link_libraries(dory_strata PRIVATE "${DORY_BUILD}/src/llama.lib" "${DORY_BUILD}/ggml/src/ggml.lib")
    set_target_properties(dory_strata PROPERTIES RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_BINARY_DIR}")
else()
    target_link_directories(dory_strata PRIVATE "${DORY_BUILD}/bin")
    target_link_libraries(dory_strata PRIVATE llama ggml)
endif()
add_custom_command(TARGET dory_strata POST_BUILD
    COMMAND "${CMAKE_COMMAND}" "-DFILE=$<TARGET_FILE:dory_strata>" -P "${CMAKE_CURRENT_SOURCE_DIR}/receipt.cmake"
    VERBATIM)
