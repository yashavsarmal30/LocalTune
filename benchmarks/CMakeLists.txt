# SPDX-License-Identifier: Apache-2.0
# Offline benchmark executables and smoke CTest targets for LocalTune.
# Intended to be included from root CMakeLists.txt via:
#   if(LOCALTUNE_BUILD_BENCHMARKS)
#       add_subdirectory(benchmarks)
#   endif()

if(DEFINED LOCALTUNE_BUILD_BENCHMARKS AND NOT LOCALTUNE_BUILD_BENCHMARKS)
    return()
endif()

if(NOT TARGET localtune_core)
    message(FATAL_ERROR "benchmarks/CMakeLists.txt requires target 'localtune_core' from the root CMake project.")
endif()

if(EXISTS "${CMAKE_SOURCE_DIR}/cmake/LocalTuneWarnings.cmake")
    include("${CMAKE_SOURCE_DIR}/cmake/LocalTuneWarnings.cmake")
endif()

function(_localtune_configure_bench_target target_name)
    target_include_directories(${target_name} PRIVATE
        "${CMAKE_SOURCE_DIR}/native"
        "${CMAKE_SOURCE_DIR}/native/finetune_ops"
    )
    target_link_libraries(${target_name} PRIVATE localtune_core)
    if(NOT DEFINED LOCALTUNE_ENABLE_TEST_ASSERTS OR LOCALTUNE_ENABLE_TEST_ASSERTS)
        if(MSVC)
            target_compile_options(${target_name} PRIVATE /UNDEBUG)
        else()
            target_compile_options(${target_name} PRIVATE -UNDEBUG)
        endif()
    endif()
    if(COMMAND localtune_apply_warnings)
        localtune_apply_warnings(${target_name} OFF)
    endif()
endfunction()

add_executable(localtune_bench bench_runner.cpp)
_localtune_configure_bench_target(localtune_bench)

add_executable(localtune_memory_matrix bench_memory_matrix.cpp)
_localtune_configure_bench_target(localtune_memory_matrix)

if(BUILD_TESTING OR BUILD_TESTS)
    enable_testing()

    add_test(NAME BenchMemoryMatrixSmoke
        COMMAND localtune_memory_matrix
                --out "${CMAKE_CURRENT_BINARY_DIR}/memory_matrix_smoke.json")
    set_tests_properties(BenchMemoryMatrixSmoke PROPERTIES LABELS "bench;resources")

    find_package(Python3 COMPONENTS Interpreter)
    if(Python3_FOUND)
        set(_lt_bench_gpt2_fixture "${CMAKE_BINARY_DIR}/fixtures/gpt2")
        if(NOT EXISTS "${_lt_bench_gpt2_fixture}/config.json")
            set(_lt_bench_gpt2_fixture "${CMAKE_CURRENT_BINARY_DIR}/fixtures/gpt2")
            execute_process(
                COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_SOURCE_DIR}/tools/make_tiny_fixture.py"
                        --out "${_lt_bench_gpt2_fixture}" --kind gpt2 --seed 42
                RESULT_VARIABLE _lt_bench_fix_rc
            )
            if(NOT _lt_bench_fix_rc EQUAL 0)
                message(FATAL_ERROR "Failed generating synthetic gpt2 fixture for BenchRunnerSmoke")
            endif()
        endif()

        add_test(NAME BenchRunnerSmoke
            COMMAND localtune_bench
                    --model "${_lt_bench_gpt2_fixture}"
                    --objective all
                    --warmup 1
                    --iters 2
                    --seq-len 8
                    --lora-rank 2
                    --check-journal
                    --out "${CMAKE_CURRENT_BINARY_DIR}/bench_smoke.json")
        set_tests_properties(BenchRunnerSmoke PROPERTIES LABELS "bench;smoke")

        add_test(NAME BenchCompareSelfTest
            COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/bench_compare.py" --self-test)
        set_tests_properties(BenchCompareSelfTest PROPERTIES LABELS "bench;smoke")
    endif()
endif()
