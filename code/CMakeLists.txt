cmake_minimum_required(VERSION 3.13)

# residue based sparse gemm
project(rassm CXX)

# CMake 3.30+ warns that its FindBoost module is going away (CMake 4 drops
# it). Use the BoostConfig.cmake that Boost 1.70+ installs instead.
if(POLICY CMP0167)
    cmake_policy(SET CMP0167 NEW)
endif()

if(CMAKE_BUILD_TYPE MATCHES DEBUG)
    message(STATUS "Building DEBUG mode")
else()
    set(CMAKE_BUILD_TYPE "Release")
endif()

set(CMAKE_MODULE_PATH "${CMAKE_MODULE_PATH};${CMAKE_CURRENT_SOURCE_DIR}/cmake")

# -march for the GCC and Clang builds on x86 and on Linux/AArch64. The Intel
# compiler build keeps -march=core-avx2, the configuration the paper used;
# pass -DRASSM_ARCH=core-avx2 to compare GCC or Clang with it like for like.
set(RASSM_ARCH "native" CACHE STRING "-march= value for the GCC and Clang builds")

# Only rassm's command line parser (program_options) needs Boost.
find_package(Boost REQUIRED COMPONENTS program_options)

# OpenMP. AppleClang does not ship OpenMP; point it at Homebrew's libomp
# (brew install libomp) when CMake does not find it by itself.
find_package(OpenMP)
if(NOT OpenMP_CXX_FOUND AND APPLE)
    execute_process(COMMAND brew --prefix libomp
                    OUTPUT_VARIABLE LIBOMP_PREFIX
                    OUTPUT_STRIP_TRAILING_WHITESPACE
                    ERROR_QUIET)
    if(NOT LIBOMP_PREFIX)
        set(LIBOMP_PREFIX "/opt/homebrew/opt/libomp")
    endif()
    if(EXISTS "${LIBOMP_PREFIX}/include/omp.h")
        message(STATUS "Using Homebrew libomp at ${LIBOMP_PREFIX}")
        add_library(rassm_openmp INTERFACE)
        target_compile_options(rassm_openmp INTERFACE -Xpreprocessor -fopenmp)
        target_include_directories(rassm_openmp INTERFACE "${LIBOMP_PREFIX}/include")
        target_link_libraries(rassm_openmp INTERFACE "${LIBOMP_PREFIX}/lib/libomp.dylib")
        add_library(OpenMP::OpenMP_CXX ALIAS rassm_openmp)
        set(OpenMP_CXX_FOUND TRUE)
    endif()
endif()
if(NOT OpenMP_CXX_FOUND)
    message(FATAL_ERROR "OpenMP was not found. On macOS run `brew install libomp`.")
endif()

# set SOURCE using the src directory
file(GLOB_RECURSE SOURCE "${CMAKE_SOURCE_DIR}/src/*.cpp")
file(GLOB_RECURSE ASPT_SOURCE "${CMAKE_SOURCE_DIR}/aspt/*.cc")

include_directories("${CMAKE_SOURCE_DIR}/include")
include_directories("${CMAKE_SOURCE_DIR}/jstream")

# add jstream/model.cc to the source
list(APPEND SOURCE "${CMAKE_SOURCE_DIR}/jstream/model.cc")

add_executable(rassm ${SOURCE})
add_executable(aspt ${ASPT_SOURCE})
target_link_libraries(rassm OpenMP::OpenMP_CXX Boost::program_options)
target_link_libraries(aspt OpenMP::OpenMP_CXX)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|i[3-6]86")
    set(RASSM_X86 TRUE)
endif()

# INTEL COMPILER -- REQUIRED FOR THESE EXPERIMENTS
if(CMAKE_CXX_COMPILER_ID STREQUAL "Intel" OR CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
    message(STATUS "Using Intel")
    target_compile_definitions(rassm PRIVATE LINUX=1 INTEL_COMPILER=1)

    # Trial Flag -- ALL EXPERIMENTS
    set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -Wall -Wno-write-strings -std=c++17 -O3 -parallel -dynamic -qopenmp -Ofast -march=core-avx2 -restrict -simd -vec -qmkl -qopt-prefetch=5 -qopt-prefetch-distance=0,4 -qopt-report=0")

else()
    # GCC and Clang. The kernels' `#pragma ivdep / vector / prefetch` hints
    # are for the Intel compiler and are ignored here.
    set(RASSM_FLAGS "-Wall -Wno-write-strings -Wno-unknown-pragmas -std=c++17 -g -O3")

    # Clang 18+ warns under -Wall about the stack variable-length arrays,
    # a GNU extension that GCC and the Intel compiler accept.
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag(-Wvla-cxx-extension RASSM_HAVE_WVLA_CXX_EXTENSION)
    if(RASSM_HAVE_WVLA_CXX_EXTENSION)
        set(RASSM_FLAGS "${RASSM_FLAGS} -Wno-vla-cxx-extension")
    endif()

    # The hand-vectorized kernels use AVX2/FMA intrinsics on x86, which GCC
    # and Clang only accept for a matching -march.
    if(RASSM_X86 OR NOT APPLE)
        set(RASSM_FLAGS "${RASSM_FLAGS} -march=${RASSM_ARCH}")
    endif()

    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        message(STATUS "Using GCC with -march=${RASSM_ARCH}")
        target_compile_definitions(rassm PRIVATE GCC_COMPILER=1)
        set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -Wextra ${RASSM_FLAGS}")
    elseif(APPLE)
        message(STATUS "Compiler Type: ${CMAKE_CXX_COMPILER_ID} (macOS)")
        set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} ${RASSM_FLAGS}")
    else()
        # Not using GNU or Intel
        message(STATUS "Compiler Type: ${CMAKE_CXX_COMPILER_ID} with -march=${RASSM_ARCH}")
        set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} ${RASSM_FLAGS} -Ofast")
        target_compile_definitions(rassm PRIVATE LINUX=1)
    endif()
endif()

# ---------------------------------------------------------------------------
# Tests: plain executables that exit 0 on success; no Boost needed.
#     make check            (builds the tests, then runs them)
# or  make <test> && ctest --output-on-failure
#   reader_conformance  Matrix Market files the reader must read or reject
#   check_strict        the correctness checks catch dropped, wrong and NaN
#                       outputs and pass correct ones
#   golden_tiling       the tiler and the ATM on synthetic matrices against
#                       tests/golden_tiling.txt; after an intended tiling
#                       change: ./golden_tiling --update <src>/code/tests/golden_tiling.txt
#   kernel_check        every SpMM and SDDMM kernel against the reference
# ---------------------------------------------------------------------------
enable_testing()

set(RASSM_TESTS reader_conformance check_strict golden_tiling kernel_check)
foreach(t ${RASSM_TESTS})
    add_executable(${t} EXCLUDE_FROM_ALL "${CMAKE_SOURCE_DIR}/tests/${t}.cpp"
                        "${CMAKE_SOURCE_DIR}/src/util.cpp" "${CMAKE_SOURCE_DIR}/src/global.cpp")
    target_include_directories(${t} PRIVATE "${CMAKE_SOURCE_DIR}/tests")
    target_link_libraries(${t} OpenMP::OpenMP_CXX)
    # The tiler's stop rules compare doubles; without fast-math every
    # compiler gives the same answer, so the golden hashes are portable.
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(${t} PRIVATE -fno-fast-math)
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "Intel")
        target_compile_options(${t} PRIVATE -fp-model=precise)
    endif()
endforeach()
target_sources(kernel_check PRIVATE "${CMAKE_SOURCE_DIR}/jstream/model.cc")

add_test(NAME reader_conformance
         COMMAND reader_conformance "${CMAKE_CURRENT_BINARY_DIR}/reader_conformance_files")
add_test(NAME check_strict COMMAND check_strict)
add_test(NAME golden_tiling COMMAND golden_tiling "${CMAKE_SOURCE_DIR}/tests/golden_tiling.txt")
add_test(NAME kernel_check COMMAND kernel_check "${CMAKE_SOURCE_DIR}/../data/test/FA.mtx")
set_tests_properties(${RASSM_TESTS} PROPERTIES TIMEOUT 600)

add_custom_target(check
    COMMAND ${CMAKE_CTEST_COMMAND} --output-on-failure
    DEPENDS ${RASSM_TESTS}
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
    COMMENT "Running the tests")
