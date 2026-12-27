include_guard()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Output all libraries and executables to one folder
set(XRAY_COMPILE_OUTPUT_FOLDER "${XRAY_SOURCE_DIR}/bin/${CMAKE_SYSTEM_PROCESSOR}/$<CONFIG>")
if(XRAY_RUNTIME_OUTPUT_DIRECTORY)
    set(XRAY_COMPILE_OUTPUT_FOLDER
        "$<IF:$<CONFIG:ReleaseMasterGold>,${XRAY_RUNTIME_OUTPUT_DIRECTORY},${XRAY_COMPILE_OUTPUT_FOLDER}>")
endif()
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${XRAY_COMPILE_OUTPUT_FOLDER}")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${XRAY_COMPILE_OUTPUT_FOLDER}")
set(CMAKE_PDB_OUTPUT_DIRECTORY "${XRAY_COMPILE_OUTPUT_FOLDER}")
if(NOT CMAKE_GENERATOR MATCHES "Ninja")
    set(CMAKE_COMPILE_PDB_OUTPUT_DIRECTORY "${XRAY_COMPILE_OUTPUT_FOLDER}")
endif()

add_compile_definitions(
    # _DEBUG, DEBUG, MIXED, NDEBUG defines
    $<$<CONFIG:Debug>:_DEBUG>
    $<$<CONFIG:Debug,Mixed>:DEBUG>
    $<$<CONFIG:Mixed>:MIXED>
    $<$<CONFIG:Release,ReleaseMasterGold>:NDEBUG>
    # Tracy profiler
    $<$<BOOL:${XRAY_ENABLE_TRACY}>:TRACY_ENABLE>
    $<$<BOOL:${XRAY_ENABLE_TRACY}>:TRACY_NO_FRAME_IMAGE>
    # Luabind
    $<$<CONFIG:Release,ReleaseMasterGold>:LUABIND_NO_EXCEPTIONS>
    $<$<CONFIG:Release,ReleaseMasterGold>:LUABIND_NO_ERROR_CHECKING>
)

# Link-time optimization
option(XRAY_ENABLE_LTO "Enable link-time optimization" ON)
set(LTO_IS_SUPPORTED NO)
string(TOUPPER "${CMAKE_BUILD_TYPE}" ipo_config)
if (XRAY_ENABLE_LTO AND (CMAKE_CONFIGURATION_TYPES OR ipo_config MATCHES "^RELEASE(MASTERGOLD)?$"))
    string(CONCAT ipo_toolchain "${CMAKE_VERSION};${CMAKE_SYSTEM_PROCESSOR};${CMAKE_EXE_LINKER_FLAGS};"
        "${CMAKE_C_COMPILER};${CMAKE_C_COMPILER_VERSION};${CMAKE_C_FLAGS};"
        "${CMAKE_CXX_COMPILER};${CMAKE_CXX_COMPILER_VERSION};${CMAKE_CXX_FLAGS}")
    string(SHA256 ipo_toolchain "${ipo_toolchain}")
    if (XRAY_IPO_SUPPORTED_FOR STREQUAL ipo_toolchain)
        set(LTO_IS_SUPPORTED YES)
    else()
        include(CheckIPOSupported)
        check_ipo_supported(RESULT LTO_IS_SUPPORTED)
        if (LTO_IS_SUPPORTED)
            set(XRAY_IPO_SUPPORTED_FOR "${ipo_toolchain}" CACHE INTERNAL "Toolchain with working link-time optimization")
        endif()
    endif()
endif()
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    # Legacy engine math aliases vector and matrix storage. Keep LTO without
    # assuming that differently typed accesses cannot refer to the same data.
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-fno-strict-aliasing>)
endif()
set(XRAY_LTO_JOBS "" CACHE STRING "Maximum parallel jobs for GCC link-time optimization on Linux")
if (LTO_IS_SUPPORTED)
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE ON)
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASEMASTERGOLD ON)
    if(MSVC_VERSION GREATER_EQUAL 1930 AND CMAKE_GENERATOR MATCHES "^Visual Studio")
        # Incremental LTCG can crash c2.dll on relink with /pathmap.
        add_link_options($<$<CONFIG:Release,ReleaseMasterGold>:/INCREMENTAL:NO>
                         $<$<CONFIG:Release,ReleaseMasterGold>:/LTCG>)
    endif()
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND XRAY_LTO_JOBS)
        # GCC's -flto=auto can start one worker per CPU even under ninja -jN.
        add_link_options($<$<CONFIG:Release,ReleaseMasterGold>:-flto=${XRAY_LTO_JOBS}>)
        if(CMAKE_GENERATOR MATCHES "Ninja")
            set_property(GLOBAL APPEND PROPERTY JOB_POOLS xray_lto=1)
            set(CMAKE_JOB_POOL_LINK xray_lto)
        endif()
    endif()
endif()

set(xray_source_roots "${XRAY_SOURCE_DIR}")
get_cmake_property(xray_overrides CACHE_VARIABLES)
list(FILTER xray_overrides INCLUDE REGEX "^FETCHCONTENT_SOURCE_DIR_XRAY_")
foreach(key IN ITEMS CMAKE_BINARY_DIR ${xray_overrides})
    if (IS_ABSOLUTE "${${key}}")
        cmake_path(IS_PREFIX XRAY_SOURCE_DIR "${${key}}" NORMALIZE inside_checkout)
        if (NOT inside_checkout)
            list(APPEND xray_source_roots "${${key}}")
        endif()
    endif()
endforeach()
list(REMOVE_DUPLICATES xray_source_roots)

# Main compiler settings
if (CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    include(XRay.Compiler.MSVC)
elseif (CMAKE_CXX_COMPILER_ID MATCHES "GNU|LCC|Clang")
    include(XRay.Compiler.GNULike)
else()
    message(FATAL_ERROR "Unsupported or unknown compiler.")
endif()

# https://gitlab.kitware.com/cmake/cmake/-/issues/25650
if (CMAKE_VERSION VERSION_EQUAL "3.28.2" AND CMAKE_UNITY_BUILD)
    message(WARNING
        "In CMake 3.28.2, precompiled headers are broken when Unity build is enabled. \
        We have to disable Unity build. Please, update to CMake 3.28.3 or downgrade to 3.28.1."
    )
    set(CMAKE_UNITY_BUILD OFF)
endif()

query_git_info(XRAY_GIT_SHA XRAY_GIT_BRANCH)

message(VERBOSE "CMAKE_UNITY_BUILD:     ${CMAKE_UNITY_BUILD}")
message(STATUS  "CMAKE_PROJECT_VERSION: ${CMAKE_PROJECT_VERSION}")
message(STATUS  "XRAY_GIT_SHA:          ${XRAY_GIT_SHA}")
message(STATUS  "XRAY_GIT_BRANCH:       ${XRAY_GIT_BRANCH}")

message(STATUS "BUILD_SHARED_LIBS:     ${BUILD_SHARED_LIBS}")
message(STATUS "LTO_IS_SUPPORTED:      ${LTO_IS_SUPPORTED}")

message(DEBUG)
message(DEBUG "C++ Flags:")
message(DEBUG "           Global: ${CMAKE_CXX_FLAGS}")
message(DEBUG "            Debug: ${CMAKE_CXX_FLAGS_DEBUG}")
message(DEBUG "            Mixed: ${CMAKE_CXX_FLAGS_MIXED}")
message(DEBUG "          Release: ${CMAKE_CXX_FLAGS_RELEASE}")
message(DEBUG "ReleaseMasterGold: ${CMAKE_CXX_FLAGS_RELEASEMASTERGOLD}")

message(DEBUG)
message(DEBUG "C Flags:")
message(DEBUG "           Global: ${CMAKE_C_FLAGS}")
message(DEBUG "            Debug: ${CMAKE_C_FLAGS_DEBUG}")
message(DEBUG "            Mixed: ${CMAKE_C_FLAGS_MIXED}")
message(DEBUG "          Release: ${CMAKE_C_FLAGS_RELEASE}")
message(DEBUG "ReleaseMasterGold: ${CMAKE_C_FLAGS_RELEASEMASTERGOLD}")
message(DEBUG)

unset(LTO_IS_SUPPORTED)
