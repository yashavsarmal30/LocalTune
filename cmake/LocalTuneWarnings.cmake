# SPDX-License-Identifier: Apache-2.0
# Reusable opt-in compiler warning flags for LocalTune targets.
include_guard(GLOBAL)

function(localtune_apply_warnings target werror)
    if(NOT TARGET "${target}")
        message(FATAL_ERROR "localtune_apply_warnings: target '${target}' does not exist")
    endif()

    if(MSVC)
        target_compile_options("${target}" PRIVATE /W4)
        if(werror)
            target_compile_options("${target}" PRIVATE /WX)
        endif()
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang" OR
           CMAKE_C_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
        target_compile_options("${target}" PRIVATE -Wall -Wextra -Wpedantic)
        if(werror)
            target_compile_options("${target}" PRIVATE -Werror)
        endif()
    endif()
endfunction()
