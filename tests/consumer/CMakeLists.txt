# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.22)
project(LocalTuneConsumerTest LANGUAGES C CXX)

find_package(LocalTune 0.1 REQUIRED CONFIG)

enable_testing()

add_executable(consumer_c consumer_c.c)
set_target_properties(consumer_c PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS OFF
    LINKER_LANGUAGE CXX
)
target_link_libraries(consumer_c PRIVATE LocalTune::core)
add_test(NAME ConsumerC11 COMMAND consumer_c)

add_executable(consumer_cpp consumer_cpp.cpp)
set_target_properties(consumer_cpp PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)
target_link_libraries(consumer_cpp PRIVATE LocalTune::core)
add_test(NAME ConsumerCXX17 COMMAND consumer_cpp)
