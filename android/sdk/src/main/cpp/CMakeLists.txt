
cmake_minimum_required(VERSION 3.22.1)
project(localtune_android_sdk LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(LOCALTUNE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../../../..")

set(BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(USE_BLAS OFF CACHE BOOL "" FORCE)
set(LOCALTUNE_WARNINGS_AS_ERRORS OFF CACHE BOOL "" FORCE)

add_subdirectory("${LOCALTUNE_ROOT}" "${CMAKE_BINARY_DIR}/localtune-core")

add_library(localtune_jni SHARED
    localtune_jni.cpp
)

find_library(log_lib log)

target_link_libraries(localtune_jni
    PRIVATE
        LocalTune::core
        $<$<BOOL:${log_lib}>:${log_lib}>
)

if(MSVC)
    target_compile_options(localtune_jni PRIVATE /W4)
else()
    target_compile_options(localtune_jni PRIVATE -Wall -Wextra -fvisibility=hidden)
    if(ANDROID)
        target_link_options(localtune_jni PRIVATE
            "-Wl,--exclude-libs,ALL"
            "-Wl,-z,max-page-size=16384"
        )
    elseif(UNIX AND NOT APPLE)
        target_link_options(localtune_jni PRIVATE "-Wl,--exclude-libs,ALL")
    endif()
endif()
