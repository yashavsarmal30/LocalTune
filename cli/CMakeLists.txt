# SPDX-License-Identifier: Apache-2.0
# Build definition for the LocalTune CLI (strictly over the public C11 ABI).
# Works both via add_subdirectory(cli) from the root CMakeLists.txt and standalone.
cmake_minimum_required(VERSION 3.22)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(LocalTuneCLI VERSION 0.1.0 LANGUAGES CXX)
    find_package(LocalTune REQUIRED)
endif()

add_executable(localtune
    main.cpp
    cli_args.cpp
    cli_output.cpp
    cli_commands.cpp
)

set_target_properties(localtune PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)

if(TARGET localtune_core)
    target_link_libraries(localtune PRIVATE localtune_core)
elseif(TARGET LocalTune::core)
    target_link_libraries(localtune PRIVATE LocalTune::core)
else()
    message(FATAL_ERROR "localtune_core / LocalTune::core target not found")
endif()

if(MSVC)
    target_compile_options(localtune PRIVATE /W4)
else()
    target_compile_options(localtune PRIVATE -Wall -Wextra -Werror)
endif()
