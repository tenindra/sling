# Copyright (c) 2027 Tenindra Abeywickrama
# SPDX-License-Identifier: MIT

# Configure via CMakePresets.json (warnings as errors): `release` builds into
# build/ (SIMD enabled); `portable` builds into build-portable/ (-DSLING_NO_SIMD=1).
cmake_minimum_required(VERSION 3.21)
project(sling LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# Strict ISO C++ so -Wpedantic catches non-standard extensions.
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
  message(FATAL_ERROR
    "SLING builds with GCC or Clang; ${CMAKE_CXX_COMPILER_ID} is not supported.")
endif()

# Enforce single-config Release in build/ and build-portable/ (prevents IDE Debug defaults).
get_property(SLING_MULTI_CONFIG GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(NOT SLING_MULTI_CONFIG AND NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
if(CMAKE_BINARY_DIR STREQUAL "${PROJECT_SOURCE_DIR}/build"
   OR CMAKE_BINARY_DIR STREQUAL "${PROJECT_SOURCE_DIR}/build-portable")
  get_filename_component(SLING_BIN_NAME "${CMAKE_BINARY_DIR}" NAME)
  if(SLING_BIN_NAME STREQUAL "build-portable")
    set(SLING_PRESET_NAME "portable")
  else()
    set(SLING_PRESET_NAME "release")
  endif()
  if(SLING_MULTI_CONFIG)
    message(FATAL_ERROR
      "${SLING_BIN_NAME}/ must hold a single Release build; configure it with "
      "`cmake --preset ${SLING_PRESET_NAME}` (a single-configuration generator).")
  elseif(NOT CMAKE_BUILD_TYPE STREQUAL "Release")
    message(FATAL_ERROR
      "${SLING_BIN_NAME}/ must hold a Release build, not ${CMAKE_BUILD_TYPE}; configure it "
      "with `cmake --preset ${SLING_PRESET_NAME}`, and put other build types in another "
      "directory.")
  endif()
endif()

# Stats instrumentation preset (build-stats/, never timed): -O3 -g without -DNDEBUG,
# enabling assertions, _GLIBCXX_ASSERTIONS, and --param cover_words=1 counters.
if(CMAKE_BUILD_TYPE STREQUAL "Stats")
  if(NOT CMAKE_CXX_FLAGS_STATS)
    set(CMAKE_CXX_FLAGS_STATS "-O3 -g" CACHE STRING
        "Compiler flags for the Stats instrumentation build" FORCE)
  endif()
  add_compile_definitions(SLING_COVER_WORDS=1 _GLIBCXX_ASSERTIONS)
endif()

add_compile_options(-Wall -Wextra -Wpedantic -Wshadow -Wconversion)

# Disable FMA contraction so TP - w * FP rounds bit-identically across methods.
add_compile_options(-ffp-contract=off)

# Host-targeted optimization when supported by the compiler.
include(CheckCXXCompilerFlag)
check_cxx_compiler_flag(-march=native SLING_HAS_MARCH_NATIVE)
if(SLING_HAS_MARCH_NATIVE)
  add_compile_options(-march=native)
else()
  message(WARNING
    "${CMAKE_CXX_COMPILER_ID} does not accept -march=native; building for its "
    "default target.")
endif()

# Pin code alignment (64B functions, 32B loops/jumps) across all targets so unrelated
# edits do not shift hot loops across fetch/cache-line boundaries (reduced identical-code
# variance from 9% to within 1% on TCGA PRAD 6-7 hits; optional if unsupported).
foreach(flag -falign-functions=64 -falign-loops=32 -falign-jumps=32)
  string(MAKE_C_IDENTIFIER "SLING_HAS${flag}" flag_var)
  check_cxx_compiler_flag(${flag} ${flag_var})
  if(${flag_var})
    add_compile_options(${flag})
  else()
    message(WARNING
      "${CMAKE_CXX_COMPILER_ID} does not support ${flag}; building without it.")
  endif()
endforeach()

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# Shared dataset I/O, CLI, output formatting, and score function.
add_library(sling_common STATIC src/common.cpp)
target_include_directories(sling_common PUBLIC src)

# Method executables (each miner target compiles src/miner.cpp with its own macros).
add_executable(bruteforce src/bruteforce.cpp)
target_link_libraries(bruteforce PRIVATE sling_common)

add_executable(sling src/sling.cpp src/miner.cpp)
target_link_libraries(sling PRIVATE sling_common)

# Query-time gene exclusion (--exclude-genes): private common.cpp keeps the option out of other binaries.
add_library(sling_exclude_lib STATIC src/miner.cpp src/common.cpp)
target_compile_definitions(sling_exclude_lib PUBLIC SLING_EXCLUDE=1)
target_include_directories(sling_exclude_lib PUBLIC src)
add_executable(sling_exclude src/sling.cpp)
target_link_libraries(sling_exclude PRIVATE sling_exclude_lib)

# Runtime-switch ablation build.
add_executable(sling_ablation src/sling.cpp src/miner.cpp)
target_link_libraries(sling_ablation PRIVATE sling_common)
target_compile_definitions(sling_ablation PRIVATE SLING_ABLATION=1)

# Greedy weighted set cover case study.
add_executable(setcover src/setcover.cpp src/miner.cpp)
target_link_libraries(setcover PRIVATE sling_common)

# w = 0 frequent itemset baselines (derived from Borgelt's MIT implementations).
add_executable(fpgrowth src/fpgrowth.cpp)
target_link_libraries(fpgrowth PRIVATE sling_common)

add_executable(eclat src/eclat.cpp)
target_link_libraries(eclat PRIVATE sling_common)

# LCM baseline (all w >= 0), built when src/lcm.cpp is present.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/lcm.cpp")
  add_executable(lcm src/lcm.cpp)
  target_link_libraries(lcm PRIVATE sling_common)
endif()

# GR-MIP case study (built when HiGHS is installed).
find_package(highs CONFIG QUIET)
if(highs_FOUND)
  add_executable(grmip src/grmip.cpp src/miner.cpp)
  target_link_libraries(grmip PRIVATE sling_common highs::highs)
else()
  message(STATUS "HiGHS not found, so grmip (the GR-MIP case study) is not built")
endif()

# Unit and command-line tests, run with `ctest --preset <preset>`.
enable_testing()
add_subdirectory(tests)
