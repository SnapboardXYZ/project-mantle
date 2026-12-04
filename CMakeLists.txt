cmake_minimum_required(VERSION 3.22)
project(project-mantle VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(MANTLE_PORTABLE "Build portable x86-64 AVX2 binaries instead of -march=native" OFF)
option(MANTLE_BUILD_TESTS "Build standalone CPU router & AVX2 tests" ON)
set(MANTLE_GGML_DIR "" CACHE PATH "Optional local llama.cpp checkout containing ggml/ (empty: FetchContent pinned commit)")
if(STRATA_GGML_DIR AND NOT MANTLE_GGML_DIR)
  set(MANTLE_GGML_DIR "${STRATA_GGML_DIR}")
endif()

find_package(Threads REQUIRED)

# Auto-detect installed NVIDIA GPU compute capabilities when CMAKE_CUDA_ARCHITECTURES is unset
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
  find_program(_nvidia_smi nvidia-smi)
  if(_nvidia_smi)
    execute_process(
      COMMAND ${_nvidia_smi} --query-gpu=compute_cap --format=csv,noheader
      OUTPUT_VARIABLE _cc_raw
      ERROR_QUIET
      OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if(_cc_raw)
      string(REPLACE "." "" _cc_clean "${_cc_raw}")
      string(REGEX REPLACE "[\r\n]+" ";" _cc_list "${_cc_clean}")
      list(REMOVE_DUPLICATES _cc_list)
      set(CMAKE_CUDA_ARCHITECTURES "${_cc_list}")
    endif()
  endif()
  if(NOT CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "70;75;80;86;89;90")
  endif()
endif()

if(NOT CMAKE_CUDA_COMPILER AND NOT DEFINED ENV{CUDACXX})
  file(GLOB _cuda_bins "/usr/local/cuda*/bin" "/opt/cuda*/bin")
  find_program(_nvcc_prog nvcc HINTS /usr/local/cuda/bin ${_cuda_bins} /usr/bin ENV CUDA_HOME PATH_SUFFIXES bin)
  if(_nvcc_prog)
    set(CMAKE_CUDA_COMPILER "${_nvcc_prog}" CACHE FILEPATH "CUDA compiler")
  endif()
endif()
enable_language(CUDA)
find_package(CUDAToolkit REQUIRED)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
string(APPEND CMAKE_CUDA_FLAGS " -Xptxas -dlcm=ca")

# Pinned ggml-cpu + ggml-base for exact llama.cpp IQ2_S / IQ3_XXS / Q4_K dot-product parity
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GGML_STATIC ON CACHE BOOL "" FORCE)
set(GGML_CUDA OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
if(MANTLE_PORTABLE)
  set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
  foreach(_f GGML_AVX GGML_AVX2 GGML_FMA GGML_F16C GGML_BMI2)
    set(${_f} ON CACHE BOOL "" FORCE)
  endforeach()
else()
  set(GGML_NATIVE ON CACHE BOOL "" FORCE)
endif()

if(MANTLE_GGML_DIR)
  add_subdirectory(${MANTLE_GGML_DIR}/ggml ${CMAKE_BINARY_DIR}/ggml EXCLUDE_FROM_ALL)
else()
  include(FetchContent)
  FetchContent_Declare(mantle_llamacpp
    GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git
    GIT_TAG 3cf03257f219afbe7334045ff7c6a06ac68c627d
    GIT_SHALLOW FALSE
  )
  FetchContent_GetProperties(mantle_llamacpp)
  if(NOT mantle_llamacpp_POPULATED)
    FetchContent_Populate(mantle_llamacpp)
  endif()
  add_subdirectory(${mantle_llamacpp_SOURCE_DIR}/ggml ${CMAKE_BINARY_DIR}/ggml EXCLUDE_FROM_ALL)
endif()

# Speculative suffix drafter & adaptive draft controller
add_library(strata_spec STATIC
  src/spec/suffix_drafter.cpp
  src/spec/controller.cpp
  src/spec/draft_policy.cpp
)
target_include_directories(strata_spec PUBLIC include)

# CPU SIMD thread pool & IQ/KQ expert kernels
add_library(strata_kernels_cpu STATIC
  src/kernels/cpu/pool.cpp
  src/kernels/cpu/expert_layout.cpp
  src/kernels/cpu/exl3_ref.cpp
  src/kernels/cpu/expert.cpp
  src/kernels/cpu/q2_avx2.cpp
  src/kernels/cpu/exl3_cpu.cpp
  src/kernels/cpu/native_expert.cpp
  src/kernels/cpu/iq_avx2.cpp
  src/kernels/cpu/iq_avx512.cpp
  src/kernels/cpu/iq_avx512_one.cpp
  src/kernels/cpu/kq_avx512.cpp
)
target_include_directories(strata_kernels_cpu PUBLIC include PRIVATE third_party/ggml)
target_link_libraries(strata_kernels_cpu PUBLIC ggml-cpu ggml-base Threads::Threads)
target_compile_definitions(strata_kernels_cpu PUBLIC STRATA_NATIVE_EXPERTS=1)

if(MSVC)
  set_source_files_properties(src/kernels/cpu/expert.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
  set_source_files_properties(src/kernels/cpu/q2_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  set_source_files_properties(src/kernels/cpu/iq_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
  set_source_files_properties(src/kernels/cpu/kq_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
  set_source_files_properties(src/kernels/cpu/iq_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2;/fp:strict")
  set_source_files_properties(src/kernels/cpu/iq_avx512_one.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
else()
  set_source_files_properties(src/kernels/cpu/expert.cpp PROPERTIES COMPILE_OPTIONS
    "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vbmi;-mf16c;-mfma"
    COMPILE_DEFINITIONS "STRATA_CPU_DPBUSD_BW=1")
  set_source_files_properties(src/kernels/cpu/q2_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
  set_source_files_properties(src/kernels/cpu/exl3_cpu.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
  set_source_files_properties(src/kernels/cpu/iq_avx512.cpp PROPERTIES COMPILE_OPTIONS
    "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vbmi;-mf16c;-mfma;-ffp-contract=off")
  set_source_files_properties(src/kernels/cpu/iq_avx2.cpp PROPERTIES COMPILE_OPTIONS
    "-mavx2;-mfma;-mf16c;-ffp-contract=off")
  set_source_files_properties(src/kernels/cpu/iq_avx512_one.cpp PROPERTIES COMPILE_OPTIONS
    "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vbmi;-mavx512vbmi;-mbmi2;-mf16c;-mfma;-ffp-contract=off")
  set_source_files_properties(src/kernels/cpu/kq_avx512.cpp PROPERTIES COMPILE_OPTIONS
    "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vbmi;-mf16c;-mfma")
endif()

# Project Mantle (`mantle-ergo`): Amazon Ergo 1.04T 64L MoE + 5L Ergo-dspark Engine
add_executable(mantle-ergo
  src/ergo/ergo_main.cpp
  src/ergo/ergo_engine.cu
  src/ergo/ergo_kernels.cu
  src/ergo/ergo_dspark.cu
  src/ergo/ergo_cpu.cpp
  src/mm3/mm3_kernels.cu
  src/mm3/mm3_gv.cu
  src/ds4/ds4_iq.cu
  src/ds4/ds4_iq_cpu.cpp
  src/ds4/ds4_gguf_cpu.cpp
)
target_include_directories(mantle-ergo PRIVATE
  include
  src/ergo
  src/mm3
  src/ds4
  third_party/ggml
)
target_link_libraries(mantle-ergo PRIVATE
  strata_spec
  strata_kernels_cpu
  CUDA::cudart
  CUDA::cublas
  CUDA::cublasLt
  Threads::Threads
)
target_compile_definitions(mantle-ergo PRIVATE MAYA_DS4_IQ_ONLY)
if(NOT MSVC AND NOT MANTLE_PORTABLE)
  set_source_files_properties(
    src/ergo/ergo_cpu.cpp
    src/ds4/ds4_iq_cpu.cpp
    src/ds4/ds4_gguf_cpu.cpp
    PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c"
  )
endif()

# Create `maya-ergo` copy alongside `mantle-ergo` for drop-in compatibility with Strata/Maya configs
add_custom_command(TARGET mantle-ergo POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
    $<TARGET_FILE:mantle-ergo>
    $<TARGET_FILE_DIR:mantle-ergo>/maya-ergo${CMAKE_EXECUTABLE_SUFFIX}
)

if(MANTLE_BUILD_TESTS)
  enable_testing()
  add_executable(ergo_cpu_test
    tests/ergo_cpu_test.cpp
    src/ergo/ergo_cpu.cpp
    src/ds4/ds4_iq_cpu.cpp
    src/ds4/ds4_gguf_cpu.cpp
  )
  target_include_directories(ergo_cpu_test PRIVATE
    include
    src/ergo
    src/ds4
    third_party/ggml
  )
  target_link_libraries(ergo_cpu_test PRIVATE strata_kernels_cpu Threads::Threads)
  if(NOT MSVC)
    target_compile_options(ergo_cpu_test PRIVATE -mavx2 -mfma -mf16c)
  endif()
  add_test(NAME ergo_cpu_test COMMAND ergo_cpu_test)
endif()

message(STATUS "Project Mantle v${PROJECT_VERSION}: CUDA_ARCHITECTURES=${CMAKE_CUDA_ARCHITECTURES}")
