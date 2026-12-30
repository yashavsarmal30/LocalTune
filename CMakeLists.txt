# Root CMake project for LocalTune unified native runtime.
cmake_minimum_required(VERSION 3.22)
project(LocalTune VERSION 0.1.0 LANGUAGES C CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/LocalTuneWarnings.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/LocalTuneSanitizers.cmake")

option(USE_NEW_AUTOGRAD_ENGINE "Enable topological autograd engine" ON)
option(AUTOGRAD_DEBUG "Enable autograd debug logging" OFF)
option(USE_ARENA_ALLOCATOR "Use arena allocator" OFF)
option(USE_BLAS "Enable optional BLAS acceleration (OFF=pure portable C++)" OFF)
option(DISABLE_MEMORY_POOL "Disable custom memory pool; use malloc/free" OFF)
option(BUILD_TESTS "Build native test executables" ON)
option(LOCALTUNE_BUILD_BENCHMARKS "Build offline benchmark executables" ON)
option(ENABLE_GPT2_DEBUG_PRINT "Enable GPT-2 forward debug print" OFF)
option(LOCALTUNE_ENABLE_TEST_ASSERTS "Keep assertions enabled in test targets" ON)
option(LOCALTUNE_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)
option(LOCALTUNE_ENABLE_SANITIZERS "Enable ASan/UBSan when supported by the toolchain" OFF)
set(LOCALTUNE_DESKTOP_ENGINE "cpp" CACHE STRING "Desktop native engine provider: cpp (default, stable) or rust (candidate)")
set_property(CACHE LOCALTUNE_DESKTOP_ENGINE PROPERTY STRINGS cpp rust)

# Platform routing: Android always retains the CMake C++17 engine without
# requiring Cargo. Desktop defaults to C++17 and fails closed if the
# incomplete Rust CMake provider is explicitly requested (zero silent fallback).
if(ANDROID)
    if(LOCALTUNE_DESKTOP_ENGINE STREQUAL "rust")
        message(FATAL_ERROR
            "LOCALTUNE_DESKTOP_ENGINE=rust is forbidden on ANDROID targets. "
            "Android retains the C++17 CMake engine.")
    endif()
    set(LOCALTUNE_EFFECTIVE_ENGINE "cpp")
elseif(LOCALTUNE_DESKTOP_ENGINE STREQUAL "cpp")
    set(LOCALTUNE_EFFECTIVE_ENGINE "cpp")
elseif(LOCALTUNE_DESKTOP_ENGINE STREQUAL "rust")
    message(FATAL_ERROR
        "LOCALTUNE_DESKTOP_ENGINE=rust is not yet enabled for CMake training/ABI builds "
        "(no automatic fallback to C++). "
        "Build the standalone Rust library and CLI under rust/ via Cargo instead.")
else()
    message(FATAL_ERROR
        "Invalid LOCALTUNE_DESKTOP_ENGINE='${LOCALTUNE_DESKTOP_ENGINE}'. Expected 'cpp' or 'rust'.")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(LOCALTUNE_CORE_SOURCES
    native/finetune_ops/energy/power_monitor.cpp
    native/finetune_ops/core/autograd_engine.cpp
    native/finetune_ops/core/backward_functions.cpp
    native/finetune_ops/core/checkpoint.cpp
    native/finetune_ops/core/dpo_loss.cpp
    native/finetune_ops/core/lm_loss.cpp
    native/finetune_ops/core/logger.cpp
    native/finetune_ops/core/memory_efficient_attention.cpp
    native/finetune_ops/core/memory_manager.cpp
    native/finetune_ops/core/ops.cpp
    native/finetune_ops/core/performance_monitor.cpp
    native/finetune_ops/core/quant_io.cpp
    native/finetune_ops/core/qwen35_ops.cpp
    native/finetune_ops/core/step_arena.cpp
    native/finetune_ops/core/tensor.cpp
    native/finetune_ops/core/tokenizer.cpp
    native/finetune_ops/core/tokenizer_bpe.cpp
    native/finetune_ops/core/tokenizer_gemma.cpp
    native/finetune_ops/core/utils.cpp
    native/finetune_ops/data/batch_provider.cpp
    native/finetune_ops/data/causal_lm_batch.cpp
    native/finetune_ops/data/kto_batch.cpp
    native/finetune_ops/data/mmlu_dataset.cpp
    native/finetune_ops/data/preference_batch.cpp
    native/finetune_ops/data/wikitext2_dataset.cpp
    native/finetune_ops/graph/auto_model.cpp
    native/finetune_ops/graph/gemma_lora_injector.cpp
    native/finetune_ops/graph/gemma_model.cpp
    native/finetune_ops/graph/gpt2_model.cpp
    native/finetune_ops/graph/llama_model.cpp
    native/finetune_ops/graph/lora_injector.cpp
    native/finetune_ops/graph/lora_saver.cpp
    native/finetune_ops/graph/model_family_adapter.cpp
    native/finetune_ops/graph/model_registry.cpp
    native/finetune_ops/graph/qwen_adapter.cpp
    native/finetune_ops/graph/qwen_model.cpp
    native/finetune_ops/graph/safetensors_loader.cpp
    native/finetune_ops/memory/parameter_sharder.cpp
    native/finetune_ops/nn/lora_linear.cpp
    native/finetune_ops/optim/adam.cpp
    native/finetune_ops/optim/auto_trainer.cpp
    native/finetune_ops/optim/dpo_trainer.cpp
    native/finetune_ops/optim/gemma_trainer.cpp
    native/finetune_ops/optim/kto_trainer.cpp
    native/finetune_ops/optim/optimizer.cpp
    native/finetune_ops/optim/preference_scoring.cpp
    native/finetune_ops/optim/trainer.cpp
    native/runtime/budget_planner.cpp
    native/runtime/checkpoint_journal.cpp
    native/runtime/job_runner.cpp
    native/runtime/jsonl_data.cpp
    native/runtime/model_inspector.cpp
    native/runtime/session.cpp
    native/api/localtune_c.cpp
)

add_library(localtune_core STATIC ${LOCALTUNE_CORE_SOURCES})
add_library(LocalTune::core ALIAS localtune_core)

target_include_directories(localtune_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/native/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/native
        ${CMAKE_CURRENT_SOURCE_DIR}/native/finetune_ops
)

add_subdirectory(cli)

if(LOCALTUNE_ENABLE_SANITIZERS)
    localtune_enable_sanitizers(localtune_core)
    localtune_enable_sanitizers(localtune)
endif()

if(MSVC)
    target_compile_options(localtune_core PRIVATE /W4)
    if(LOCALTUNE_WARNINGS_AS_ERRORS)
        target_compile_options(localtune_core PRIVATE /WX)
    endif()
else()
    target_compile_options(localtune_core PRIVATE -Wall -Wextra)
    if(LOCALTUNE_WARNINGS_AS_ERRORS)
        target_compile_options(localtune_core PRIVATE -Werror)
    endif()
endif()

if(AUTOGRAD_DEBUG)
    target_compile_definitions(localtune_core PUBLIC AUTOGRAD_DEBUG)
endif()
if(USE_NEW_AUTOGRAD_ENGINE)
    target_compile_definitions(localtune_core PUBLIC USE_NEW_AUTOGRAD_ENGINE)
endif()
if(USE_ARENA_ALLOCATOR)
    target_compile_definitions(localtune_core PUBLIC USE_ARENA_ALLOCATOR)
endif()
if(DISABLE_MEMORY_POOL)
    target_compile_definitions(localtune_core PUBLIC DISABLE_MEMORY_POOL)
endif()
if(ENABLE_GPT2_DEBUG_PRINT)
    target_compile_definitions(localtune_core PUBLIC ENABLE_GPT2_DEBUG_PRINT)
endif()

if(USE_BLAS)
    if(APPLE)
        find_library(ACCELERATE_LIBRARY Accelerate)
        if(ACCELERATE_LIBRARY)
            target_link_libraries(localtune_core PUBLIC ${ACCELERATE_LIBRARY})
            target_compile_definitions(localtune_core PUBLIC USE_BLAS)
        else()
            message(FATAL_ERROR "USE_BLAS=ON requested, but Accelerate was not found.")
        endif()
    else()
        find_package(BLAS REQUIRED)
        target_link_libraries(localtune_core PUBLIC ${BLAS_LIBRARIES})
        target_compile_definitions(localtune_core PUBLIC USE_BLAS)
    endif()
else()
    target_compile_definitions(localtune_core PUBLIC DISABLE_BLAS_COMPLETELY)
endif()

find_package(Threads REQUIRED)
target_link_libraries(localtune_core PUBLIC Threads::Threads)
if(WIN32)
    target_link_libraries(localtune_core PUBLIC psapi)
endif()

set_target_properties(localtune_core PROPERTIES
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
    OUTPUT_NAME localtune_core
    EXPORT_NAME core
    VERSION ${PROJECT_VERSION}
    POSITION_INDEPENDENT_CODE ON
)

install(TARGETS localtune_core localtune
    EXPORT LocalTuneTargets
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/native/include/localtune"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
    FILES_MATCHING
        PATTERN "*.h"
        PATTERN "*.hpp"
)

install(EXPORT LocalTuneTargets
    FILE LocalTuneTargets.cmake
    NAMESPACE LocalTune::
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/LocalTune"
)

write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/LocalTuneConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)

configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/LocalTuneConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/LocalTuneConfig.cmake"
    INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/LocalTune"
)

install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/LocalTuneConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/LocalTuneConfigVersion.cmake"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/LocalTune"
)

install(FILES
    "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE"
    "${CMAKE_CURRENT_SOURCE_DIR}/THIRD_PARTY_NOTICES.md"
    DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/LocalTune"
)

install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/LICENSES/"
    DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/LocalTune/LICENSES"
)

function(localtune_add_test target_name test_name source_path labels)
    add_executable(${target_name} "${source_path}")
    target_include_directories(${target_name} PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/native"
        "${CMAKE_CURRENT_SOURCE_DIR}/native/finetune_ops"
    )
    target_link_libraries(${target_name} PRIVATE localtune_core)
    if(LOCALTUNE_ENABLE_TEST_ASSERTS)
        if(MSVC)
            target_compile_options(${target_name} PRIVATE /UNDEBUG)
        else()
            target_compile_options(${target_name} PRIVATE -UNDEBUG)
        endif()
    endif()
    add_test(NAME ${test_name} COMMAND ${target_name} ${ARGN})
    set_tests_properties(${test_name} PROPERTIES LABELS "${labels}")
endfunction()

if(BUILD_TESTS)
    enable_testing()

    if(USE_NEW_AUTOGRAD_ENGINE)
        localtune_add_test(test_streaming_attention StreamingAttentionParity
            native/finetune_ops/core/test_streaming_attention.cpp "autograd")
        localtune_add_test(test_activation_checkpoint activation_checkpoint
            native/finetune_ops/core/test_activation_checkpoint.cpp "resources")
        localtune_add_test(test_parameter_offload parameter_offload
            native/finetune_ops/core/test_parameter_offload.cpp "resources")
        localtune_add_test(test_model_memory_optimizations model_memory_optimizations
            native/finetune_ops/core/test_model_memory_optimizations.cpp "resources")
        localtune_add_test(test_gemma_trainer GemmaTrainer
            native/finetune_ops/optim/test_gemma_trainer.cpp "sft")
        localtune_add_test(test_qwen_architecture QwenArchitecture
            native/finetune_ops/graph/test_qwen_architecture.cpp "models")
        localtune_add_test(test_qwen35_ops Qwen35OpsGradients
            native/finetune_ops/core/test_qwen35_ops.cpp "autograd")
        localtune_add_test(test_qwen_hf_parity QwenHFParity
            native/finetune_ops/graph/test_qwen_hf_parity.cpp "models")
        set_tests_properties(QwenHFParity PROPERTIES SKIP_RETURN_CODE 77)
        localtune_add_test(test_qwen_head QwenHead
            native/finetune_ops/optim/test_qwen_head.cpp "models")
        localtune_add_test(test_reshape_autograd ReshapeAutograd
            native/finetune_ops/core/test_reshape_autograd.cpp "autograd")
        localtune_add_test(test_qwen_reshape_fd QwenReshapeFiniteDifference
            native/finetune_ops/graph/test_qwen_reshape_fd.cpp "autograd"
            "${CMAKE_CURRENT_BINARY_DIR}/qwen_reshape_fd.csv")
    endif()

    localtune_add_test(test_power_monitor PowerMonitor
        native/finetune_ops/energy/test_power_monitor.cpp "resources")
    localtune_add_test(test_optimizer_grad_norm OptimizerGradNorm
        native/finetune_ops/optim/test_optimizer_grad_norm.cpp "autograd")
    localtune_add_test(test_lm_loss_large_vocab LMLossLargeVocabulary
        native/finetune_ops/core/test_lm_loss_large_vocab.cpp "sft")
    localtune_add_test(test_tensor_iteration TensorIteration
        native/finetune_ops/optim/test_tensor_iteration.cpp "models")
    localtune_add_test(test_qkt_softmax_grad QKTSoftmaxGrad
        native/finetune_ops/optim/test_qkt_softmax_grad.cpp "autograd")
    localtune_add_test(test_rmsnorm_unit RMSNormUnit
        native/finetune_ops/optim/test_rmsnorm_unit.cpp "autograd")
    localtune_add_test(test_repeat_kv_softmax_grad RepeatKVSoftmaxGrad
        native/finetune_ops/optim/test_repeat_kv_softmax_grad.cpp "autograd")
    localtune_add_test(test_attention_single_layer_backward AttentionSingleLayerBackward
        native/finetune_ops/optim/test_attention_single_layer_backward.cpp "autograd")
    localtune_add_test(test_lora_linear LoRALinearUnit
        native/finetune_ops/nn/test_lora_linear.cpp "sft")
    localtune_add_test(test_lora_roundtrip LoRARoundTrip
        native/finetune_ops/graph/test_lora_roundtrip.cpp "sft")
    localtune_add_test(test_model_registry ModelRegistry
        native/finetune_ops/graph/test_model_registry.cpp "models")
    localtune_add_test(test_auto_model AutoModel
        native/finetune_ops/graph/test_auto_model.cpp "models")
    localtune_add_test(test_gpt2_lora_two_step_smoke GPT2LoRATwoStepSmoke
        native/finetune_ops/optim/test_gpt2_lora_two_step_smoke.cpp "sft")
    localtune_add_test(test_gemma_lora_roundtrip GemmaLoRARoundTrip
        native/finetune_ops/graph/test_gemma_lora_roundtrip.cpp "sft")
    localtune_add_test(test_memory_efficient_attention_grad MemoryEfficientAttentionGrad
        native/finetune_ops/core/test_memory_efficient_attention_grad.cpp "autograd")
    localtune_add_test(test_apply_rope_layout ApplyRoPELayout
        native/finetune_ops/core/test_apply_rope_layout.cpp "models")
    localtune_add_test(test_autograd_leaf_accum AutogradLeafAccum
        native/finetune_ops/core/test_autograd_leaf_accum.cpp "autograd")
    localtune_add_test(test_dtype_mixed_precision DTypeMixedPrecision
        native/finetune_ops/core/test_dtype_mixed_precision.cpp "models")
    localtune_add_test(test_tensor_slice TensorSlice
        native/finetune_ops/core/test_tensor_slice.cpp "models")
    localtune_add_test(test_selected_token_lm_loss SelectedTokenLMLoss
        native/finetune_ops/core/test_selected_token_lm_loss.cpp "sft")
    localtune_add_test(test_tokenizer_factory TokenizerFactory
        native/finetune_ops/core/test_tokenizer_factory.cpp "models")
    localtune_add_test(test_tokenizer_hf_golden TokenizerHFGolden
        native/finetune_ops/core/test_tokenizer_hf_golden.cpp "models")
    localtune_add_test(test_wikitext_streaming WikiTextStreaming
        native/finetune_ops/data/test_wikitext_streaming.cpp "sft")
    localtune_add_test(test_jsonl_mask_alignment JsonlMaskAlignment
        native/finetune_ops/data/test_jsonl_mask_alignment.cpp "sft")
    localtune_add_test(test_dpo_loss DPOLoss
        native/finetune_ops/core/test_dpo_loss.cpp "dpo;kto")
    localtune_add_test(test_causal_lm_batch CausalLMBatch
        native/finetune_ops/data/test_causal_lm_batch.cpp "sft")
    localtune_add_test(test_preference_batch PreferenceBatch
        native/finetune_ops/data/test_preference_batch.cpp "dpo")
    localtune_add_test(test_lora_step_alignment LoRAStepAlignment
        native/finetune_ops/nn/test_lora_step_alignment.cpp "sft")
    localtune_add_test(test_dpo_trainer DPOTrainer
        native/finetune_ops/optim/test_dpo_trainer.cpp "dpo")
    localtune_add_test(test_kto_trainer KTOTrainer
        native/finetune_ops/optim/test_kto_trainer.cpp "kto")
    localtune_add_test(test_dpo_native_smoke DPONativeSmoke
        native/finetune_ops/optim/test_dpo_native_smoke.cpp "dpo")
    localtune_add_test(test_llama_architecture LlamaArchitecture
        native/finetune_ops/graph/test_llama_architecture.cpp "models")
    localtune_add_test(test_llama_smoke LlamaSmoke
        native/finetune_ops/graph/test_llama_smoke.cpp "models")

    find_package(Python3 COMPONENTS Interpreter)
    if(Python3_FOUND)
        set(LT_FIXTURE_ROOT "${CMAKE_CURRENT_BINARY_DIR}/fixtures")
        foreach(kind gpt2 tied-qwen bad-index missing-shard bad-shape bad-dtype)
            execute_process(
                COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tools/make_tiny_fixture.py"
                        --out "${LT_FIXTURE_ROOT}/${kind}" --kind "${kind}" --seed 42
                RESULT_VARIABLE _lt_fix_rc
            )
            if(NOT _lt_fix_rc EQUAL 0)
                message(FATAL_ERROR "Failed generating synthetic fixture: ${kind}")
            endif()
        endforeach()

        localtune_add_test(test_phase03_api Phase03API
            tests/test_phase03_api.cpp "abi"
            "${LT_FIXTURE_ROOT}/gpt2"
            "${LT_FIXTURE_ROOT}/bad-index")

        localtune_add_test(test_phase04_models Phase04Models
            tests/test_phase04_models.cpp "models"
            "${LT_FIXTURE_ROOT}/gpt2"
            "${LT_FIXTURE_ROOT}/tied-qwen"
            "${LT_FIXTURE_ROOT}/bad-index"
            "${LT_FIXTURE_ROOT}/missing-shard"
            "${LT_FIXTURE_ROOT}/bad-shape"
            "${LT_FIXTURE_ROOT}/bad-dtype")

        add_test(NAME CLIInspectGPT2
            COMMAND localtune inspect --model "${LT_FIXTURE_ROOT}/gpt2" --json)
        set_tests_properties(CLIInspectGPT2 PROPERTIES LABELS "abi;cli")

        add_test(NAME CLIInspectBadIndexRejects
            COMMAND localtune inspect --model "${LT_FIXTURE_ROOT}/bad-index" --json)
        set_tests_properties(CLIInspectBadIndexRejects PROPERTIES
            WILL_FAIL TRUE
            LABELS "abi;cli")

        add_test(NAME CLICapabilities
            COMMAND localtune capabilities --json)
        set_tests_properties(CLICapabilities PROPERTIES LABELS "abi;cli")

        add_test(NAME CLIE2E
            COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cli_e2e.py"
                    "$<TARGET_FILE:localtune>"
                    "${LT_FIXTURE_ROOT}/gpt2"
                    "${LT_FIXTURE_ROOT}/bad-index"
                    "${CMAKE_CURRENT_SOURCE_DIR}/examples")
        set_tests_properties(CLIE2E PROPERTIES LABELS "abi;cli;sft;dpo;kto;resume;resources")

        localtune_add_test(test_jsonl_v1 JsonlV1
            tests/test_jsonl_v1.cpp "sft;dpo;kto;privacy")

        localtune_add_test(test_phase05_07_training Phase05_07Training
            tests/test_phase05_07_training.cpp "sft;dpo;kto"
            "${LT_FIXTURE_ROOT}/gpt2"
            "${LT_FIXTURE_ROOT}/tied-qwen")

        localtune_add_test(test_phase08_09_runtime Phase08_09Runtime
            tests/test_phase08_09_runtime.cpp "resume;resources")
    endif()
endif()

if(LOCALTUNE_BUILD_BENCHMARKS)
    add_subdirectory(benchmarks)
endif()

message(STATUS "LocalTune v${PROJECT_VERSION}: engine=${LOCALTUNE_EFFECTIVE_ENGINE} android=${ANDROID} autograd=${USE_NEW_AUTOGRAD_ENGINE} blas=${USE_BLAS} tests=${BUILD_TESTS} benchmarks=${LOCALTUNE_BUILD_BENCHMARKS}")
