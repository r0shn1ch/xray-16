include(FetchContent)

set(NVRHI_BUILD_SHARED OFF CACHE BOOL "Build NVRHI as a static library" FORCE)
set(NVRHI_WITH_DX11 OFF CACHE BOOL "Build the NVRHI D3D11 backend" FORCE)
include(CMakeDependentOption)
cmake_dependent_option(XRAY_NVRHI_D3D12 "Build the NVRHI D3D12 backend" OFF "WIN32" OFF)
set(NVRHI_WITH_DX12 "${XRAY_NVRHI_D3D12}" CACHE BOOL "Build NVRHI D3D12" FORCE)
cmake_dependent_option(XRAY_NVRHI_METAL "Build the NVRHI Metal 3 backend" OFF "APPLE" OFF)
set(NVRHI_WITH_METAL3 "${XRAY_NVRHI_METAL}" CACHE BOOL "Build NVRHI Metal 3" FORCE)
set(NVRHI_WITH_RTXMU OFF CACHE BOOL "Build NVRHI with RTXMU" FORCE)
set(NVRHI_WITH_VULKAN ON CACHE BOOL "Build the NVRHI Vulkan backend" FORCE)
set(NVRHI_FETCH_VULKAN_HEADERS OFF CACHE BOOL "Use the engine's Vulkan headers" FORCE)
set(NVRHI_INSTALL OFF CACHE BOOL "Install NVRHI" FORCE)
if (CMAKE_SIZEOF_VOID_P EQUAL 4)
    include(AndroidVulkan32)
    set(xray_nvrhi_patch SOURCE_SUBDIR defer-32)
    if (ANDROID)
        list(APPEND xray_nvrhi_patch SOURCE_DIR "${CMAKE_CURRENT_BINARY_DIR}/_deps/nvrhi-armv7")
    endif()
endif()
set(xray_nvrhi_revision 1f503c0e06465025b73e6357f7b7ea82a710555c)
find_package(Git 2.25 QUIET)
if(Git_FOUND AND NOT XRAY_NVRHI_METAL)
    # The Metal shader converter accounts for almost the entire archive.
    set(xray_nvrhi_download DOWNLOAD_COMMAND "${CMAKE_COMMAND}"
        "-Ddestination=<SOURCE_DIR>"
        "-Drepository=https://github.com/OpenXRay/NVRHI.git"
        "-Drevision=${xray_nvrhi_revision}"
        "-Dtree=cmake,include,src,tools"
        -P "${CMAKE_CURRENT_LIST_DIR}/FetchGitTree.cmake")
else()
    set(xray_nvrhi_download
        URL "https://codeload.github.com/OpenXRay/NVRHI/tar.gz/${xray_nvrhi_revision}"
        URL_HASH SHA256=6d163b73533fc3ffee961ada2a56108ba8243b142e063f18b1d1726cf9bec5bc)
endif()
FetchContent_Declare(xray_nvrhi ${xray_nvrhi_patch} ${xray_nvrhi_download})
FetchContent_MakeAvailable(xray_nvrhi)
if (CMAKE_SIZEOF_VOID_P EQUAL 4)
    include(StageSdk)
    xray_stage_sdk(xray_nvrhi)
    xray_patch_nvrhi32("${xray_nvrhi_SOURCE_DIR}")
    add_subdirectory("${xray_nvrhi_SOURCE_DIR}" "${xray_nvrhi_BINARY_DIR}")
    target_compile_definitions(nvrhi_vk PUBLIC VULKAN_HPP_TYPESAFE_CONVERSION)
endif()

add_library(xrNvrhi INTERFACE)
target_link_libraries(xrNvrhi INTERFACE nvrhi)

add_library(xrNvrhiVulkan INTERFACE)
target_link_libraries(xrNvrhiVulkan INTERFACE xrNvrhi)
if (TARGET nvrhi_vk)
    # Separate translation units contain same-named Vulkan helpers.
    set_target_properties(nvrhi_vk PROPERTIES UNITY_BUILD OFF)
    include(NvrhiSubpasses)
    # Vulkan backend objects call helpers in the core static archive. Declare
    # that dependency so consumers also resolve it with one-pass linkers.
    target_link_libraries(nvrhi_vk PUBLIC nvrhi)
    target_link_libraries(xrNvrhiVulkan INTERFACE nvrhi_vk)
    target_compile_definitions(xrNvrhiVulkan INTERFACE XRAY_HAS_NVRHI_VULKAN)
    if (MSVC)
        target_compile_options(nvrhi_vk PRIVATE /EHsc)
    endif()
endif()
if (TARGET nvrhi_d3d12)
    add_library(xrNvrhiD3D12 INTERFACE)
    target_link_libraries(xrNvrhiD3D12 INTERFACE nvrhi_d3d12 xrNvrhi)
endif()
if (TARGET nvrhi_metal3)
    add_library(xrNvrhiMetal INTERFACE)
    target_link_libraries(xrNvrhiMetal INTERFACE nvrhi_metal3 xrNvrhi)
endif()
set(XRAY_NVRHI_LIBRARIES xrNvrhiVulkan)
get_target_property(XRAY_NVRHI_INCLUDE_DIRS nvrhi INTERFACE_INCLUDE_DIRECTORIES)
if (MSVC)
    target_compile_options(nvrhi PRIVATE /EHsc)
endif()

add_library(xrRenderGraph INTERFACE)
target_link_libraries(xrRenderGraph INTERFACE xrNvrhi)
