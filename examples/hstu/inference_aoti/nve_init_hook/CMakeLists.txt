# Copyright 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.18)
project(nve_init_hook LANGUAGES CXX)

# Use the same version-isolated loader plugins as native C++ replay. The hook
# itself must not link either generation of NVE or register its Torch operators.
set(NVE_INSTALL_ROOT "/opt/nve" CACHE PATH "NVE install root")
add_library(nve_init_hook SHARED
    nve_init_hook.cpp
    ../cpp_inference/nve_loader_plugin.cpp)
target_compile_features(nve_init_hook PRIVATE cxx_std_17)
target_compile_definitions(nve_init_hook PRIVATE
    RECSYS_NVE_INSTALL_ROOT="${NVE_INSTALL_ROOT}")
target_include_directories(nve_init_hook PRIVATE ../cpp_inference)
target_link_libraries(nve_init_hook PRIVATE ${CMAKE_DL_LIBS})
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 9)
  target_link_libraries(nve_init_hook PRIVATE stdc++fs)
endif()
