include(FetchContent)

# The renderer uses the header directly. The dependency's CMake project builds its demo.
FetchContent_Declare(xray_bcdec
    URL https://raw.githubusercontent.com/iOrange/bcdec/80859ed3b7afb1c527a2a99d70c61457bea72d0c/bcdec.h
    URL_HASH SHA256=134520764d96f70a27db814173616c89ad85db95fbd3328417c7a8c77e7ca189
    DOWNLOAD_NO_EXTRACT TRUE
    INACTIVITY_TIMEOUT 120
    SOURCE_SUBDIR include
)
FetchContent_MakeAvailable(xray_bcdec)

set(MESHOPT_BUILD_DEMO OFF CACHE BOOL "Build the meshoptimizer demo" FORCE)
set(MESHOPT_BUILD_GLTFPACK OFF CACHE BOOL "Build meshoptimizer gltfpack" FORCE)
set(MESHOPT_BUILD_SHARED_LIBS OFF CACHE BOOL "Build meshoptimizer as a static library" FORCE)
set(MESHOPT_INSTALL OFF CACHE BOOL "Install meshoptimizer" FORCE)
FetchContent_Declare(xray_meshoptimizer
    INACTIVITY_TIMEOUT 120
    URL https://codeload.github.com/zeux/meshoptimizer/tar.gz/f105bb570c4fa16a687e869f1bcf9d4b84158e23
    URL_HASH SHA256=c0bcf8adb5dc84727510d63e1e14e69a0b15aa056357c82664f152f647c86ac2
)
FetchContent_MakeAvailable(xray_meshoptimizer)

if (CMAKE_HOST_WIN32)
    # Vulkan shader compilation uses glslang and does not load the DX12 tools.
    string(JOIN "," xray_fsr3_patterns /sdk/CMakeLists.txt /sdk/LICENSE.txt /sdk/toolchain.cmake /sdk/include/ /sdk/src/
        /sdk/tools/binary_store/FidelityFX_SC.exe /sdk/tools/binary_store/glslangValidator.exe)
    set(xray_fsr3_selection "-Dpatterns=${xray_fsr3_patterns}")
else()
    string(JOIN "," xray_fsr3_tree sdk/include sdk/src sdk/tools/ffx_shader_compiler/src
        sdk/tools/ffx_shader_compiler/libs/MD5 sdk/tools/ffx_shader_compiler/libs/SPIRV-Reflect
        sdk/tools/ffx_shader_compiler/libs/tiny-process-library)
    set(xray_fsr3_selection "-Dtree=${xray_fsr3_tree}")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/FixFsrSwapchain.cmake")
set(xray_fsr3_fetch
    "${CMAKE_COMMAND}"
    "-Ddestination=<SOURCE_DIR>"
    "-Drepository=https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK.git"
    "-Drevision=c6efa6bf7f2027b3ec94f28578bb5965eabb9e55"
    "${xray_fsr3_selection}"
    -P "${CMAKE_CURRENT_LIST_DIR}/FetchGitTree.cmake"
)

include(StageSdk)
include(ffx/FidelityFX)

function(xray_fsr_archives platform build_dir)
    foreach(component backend_vk fsr3 fsr3upscaler opticalflow frameinterpolation)
        set(target ffx_${component}_${platform})
        if (ANDROID AND xray_fsr_android_port)
            target_include_directories(${target} PRIVATE "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/ffx")
            target_compile_options(${target} PRIVATE -include "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/ffx/FfxCompat.h")
        endif()
        set_target_properties(${target} PROPERTIES ARCHIVE_OUTPUT_DIRECTORY "${build_dir}/lib/$<CONFIG>")
        foreach(config DEBUG MIXED RELEASE RELEASEMASTERGOLD RELWITHDEBINFO)
            set_property(TARGET ${target} PROPERTY ARCHIVE_OUTPUT_DIRECTORY_${config})
        endforeach()
    endforeach()
endfunction()

function(xray_prepare_fsr name)
    xray_stage_sdk(${name})
    set(sdk "${${name}_SOURCE_DIR}/sdk")
    xray_fsr_shaders("${sdk}")
    if (ANDROID)
        file(STRINGS "${sdk}/CMakeLists.txt" android_backend REGEX "VK_ANDROID_ARM64")
        if (NOT android_backend)
            xray_prepare_android_fsr("${sdk}")
            set(xray_fsr_android_port TRUE PARENT_SCOPE)
        endif()
    endif()
    include(FixFsrLumaHistory)
    if (ANDROID AND ANDROID_ABI STREQUAL "armeabi-v7a")
        xray_patch_fsr32("${sdk}")
    endif()
    xray_fix_fsr_swapchain("${sdk}")
    set(${name}_SOURCE_DIR "${${name}_SOURCE_DIR}" PARENT_SCOPE)
endfunction()

if (WIN32 AND CMAKE_SIZEOF_VOID_P EQUAL 8 AND
        (CMAKE_GENERATOR_PLATFORM STREQUAL "x64" OR CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64)$"))
    set(FFX_API_BACKEND VK_X64 CACHE STRING "FidelityFX Vulkan backend" FORCE)
    set(FFX_FSR3 ON CACHE BOOL "Build FidelityFX FSR3" FORCE)
    set(FFX_AUTO_COMPILE_SHADERS ON CACHE BOOL "Compile FidelityFX shaders" FORCE)
    set(FFX_BUILD_AS_DLL OFF CACHE BOOL "Build FidelityFX as a shared library" FORCE)
    # Keep the engine's configurations in the SDK's generated projects.
    # The SDK toolchain sets its own configuration list before project().
    get_property(xray_fsr3_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
    if (xray_fsr3_multi_config)
        set(xray_fsr3_project_hook "${CMAKE_CURRENT_BINARY_DIR}/FidelityFXConfigurations.cmake")
        file(CONFIGURE OUTPUT "${xray_fsr3_project_hook}"
            CONTENT "set(CMAKE_CONFIGURATION_TYPES \"@CMAKE_CONFIGURATION_TYPES@\")\n" @ONLY)
        set(CMAKE_PROJECT_FidelityFX-SDK_VK_x64_INCLUDE "${xray_fsr3_project_hook}")
    endif()
    FetchContent_Declare(xray_fsr3_windows
        DOWNLOAD_COMMAND ${xray_fsr3_fetch}
        SOURCE_SUBDIR defer-sdk
    )
    # SDK archives include shared utility sources. Keep them in separate
    # objects so the linker can pull a single definition of each utility.
    set(xray_fsr3_unity_build "${CMAKE_UNITY_BUILD}")
    set(CMAKE_UNITY_BUILD OFF)
    FetchContent_MakeAvailable(xray_fsr3_windows)
    xray_prepare_fsr(xray_fsr3_windows)
    add_subdirectory("${xray_fsr3_windows_SOURCE_DIR}/sdk" "${xray_fsr3_windows_BINARY_DIR}")
    xray_fsr_archives(x64 "${xray_fsr3_windows_BINARY_DIR}")
    if (CMAKE_GENERATOR MATCHES "^Ninja")
        # The SDK forces VS platform variables into the parent cache, breaking try_compile.
        unset(CMAKE_GENERATOR_PLATFORM CACHE)
        unset(CMAKE_VS_PLATFORM_NAME CACHE)
    endif()
    set(CMAKE_UNITY_BUILD "${xray_fsr3_unity_build}")
    unset(xray_fsr3_unity_build)
    if (xray_fsr3_multi_config)
        unset(CMAKE_PROJECT_FidelityFX-SDK_VK_x64_INCLUDE)
    endif()
endif()

function(xray_fsr3_android_source target path original replacement)
    set(source "${xray_better_fsr3_SOURCE_DIR}/${path}")
    get_target_property(sources ${target} SOURCES)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${source}")
    file(READ "${source}" content)
    string(REPLACE "${original}" "${replacement}" patched "${content}")
    if(NOT source IN_LIST sources OR patched STREQUAL content)
        message(FATAL_ERROR "Unexpected Better FSR3 source: ${path}")
    endif()
    get_filename_component(directory "${source}" DIRECTORY)
    get_filename_component(name "${source}" NAME)
    set(output "${xray_better_fsr3_BINARY_DIR}/${name}")
    file(CONFIGURE OUTPUT "${output}" CONTENT "${patched}" @ONLY)
    list(REMOVE_ITEM sources "${source}")
    set_property(TARGET ${target} PROPERTY SOURCES "${sources};${output}")
    target_include_directories(${target} PRIVATE "${directory}")
endfunction()

function(xray_add_better_fsr3)
    set(BUILD_TESTING OFF)
    set(BUILD_SHARED_LIBS OFF)
    set(CMAKE_UNITY_BUILD OFF)
    set(FFXM_INSTALL OFF)
    set(FFXM_USE_PREBUILT_SHADERS ON)
    FetchContent_Declare(xray_better_fsr3
        DOWNLOAD_COMMAND "${CMAKE_COMMAND}" "-Ddestination=<SOURCE_DIR>"
            "-Drepository=https://github.com/octavia-23/better-fsr3-android.git"
            "-Drevision=b272bcbeedfd97508a6c965901c20729f66a9b8c"
            "-Dtree=LICENSES,cmake,include,res,src"
            -P "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/FetchGitTree.cmake"
    )
    FetchContent_MakeAvailable(xray_better_fsr3)
    # Each prebuilt RCAS workgroup covers a 16x16 tile using 64 lanes.
    xray_fsr3_android_source(Arm_ASR_api src/components/fsr3upscaler/ffxm_fsr3upscaler.cpp
        [[(pendingConstants.upscaleSize[0] + 63) / 64;
            const uint32_t dispatchRcasY = pendingConstants.upscaleSize[1];]]
        [[(pendingConstants.upscaleSize[0] + 15) / 16;
            const uint32_t dispatchRcasY = (pendingConstants.upscaleSize[1] + 15) / 16;]])
    # The engine samples a transfer copy of the depth buffer without attachment usage.
    xray_fsr3_android_source(Arm_ASR_backend src/backends/vk/ffxm_vk.cpp
        [[return usage & FFXM_RESOURCE_USAGE_DEPTHTARGET
            ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;]]
        [[return VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;]])
    target_compile_definitions(Arm_ASR_backend PRIVATE
        vkGetPhysicalDeviceProperties2=xrayFsrGetPhysicalDeviceProperties2
        vkGetPhysicalDeviceFeatures2=xrayFsrGetPhysicalDeviceFeatures2
    )
    configure_file("${xray_better_fsr3_SOURCE_DIR}/LICENSES/MIT.txt" "${CMAKE_BINARY_DIR}/BetterFSR3-MIT.txt" COPYONLY)
endfunction()

if (ANDROID AND ANDROID_ABI MATCHES "^(arm64-v8a|x86_64)$")
    xray_add_better_fsr3()
endif()

if (ANDROID AND ANDROID_ABI MATCHES "^(arm64-v8a|armeabi-v7a)$")
    # The SDK uses the ARM64 target name for both ARM ABIs.
    if (ANDROID_ABI STREQUAL "armeabi-v7a")
        set(xray_fsr3_source SOURCE_DIR "${CMAKE_CURRENT_BINARY_DIR}/_deps/fsr3-armv7"
            BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/_deps/fsr3-armv7-build")
    endif()
    set(FFX_API_BACKEND VK_ANDROID_ARM64 CACHE STRING "FidelityFX Vulkan Android backend" FORCE)
    set(FFX_FSR3 ON CACHE BOOL "Build FidelityFX FSR3" FORCE)
    set(FFX_AUTO_COMPILE_SHADERS ON CACHE BOOL "Compile FidelityFX shaders" FORCE)
    set(FFX_BUILD_AS_DLL OFF CACHE BOOL "Build FidelityFX as a shared library" FORCE)
    # Configure the SDK only after the host shader compiler is available.
    FetchContent_Declare(xray_fsr3_android
        ${xray_fsr3_source}
        DOWNLOAD_COMMAND ${xray_fsr3_fetch}
        SOURCE_SUBDIR defer-sdk
    )
    set(xray_fsr3_unity_build "${CMAKE_UNITY_BUILD}")
    set(CMAKE_UNITY_BUILD OFF)
    FetchContent_MakeAvailable(xray_fsr3_android)
    xray_prepare_fsr(xray_fsr3_android)
    if (NOT CMAKE_HOST_WIN32)
        if (NOT FFX_SC_EXECUTABLE)
            find_program(FFX_SC_EXECUTABLE NAMES FidelityFX_SC NO_CMAKE_FIND_ROOT_PATH)
        endif()
        if (NOT FFX_SC_EXECUTABLE)
            set(ffx_host_source "${xray_fsr3_android_SOURCE_DIR}/sdk/tools/ffx_shader_compiler")
            set(ffx_host_build "${xray_fsr3_android_BINARY_DIR}/host-shader-compiler")
            if (xray_fsr_android_port)
                set(ffx_host_project "${CMAKE_CURRENT_LIST_DIR}/ffx")
                set(ffx_host_compiler "${ffx_host_build}/FidelityFX_SC")
                set(ffx_host_args "-DFFX_SOURCE=${ffx_host_source}")
            else()
                set(ffx_host_project "${ffx_host_source}")
                set(ffx_host_compiler "${ffx_host_source}/bin/FidelityFX_SC")
                set(ffx_host_args -DFFX_SC_GLSL_ONLY=ON)
            endif()
            if (xray_fsr_android_port OR NOT EXISTS "${ffx_host_compiler}")
                execute_process(
                    COMMAND "${CMAKE_COMMAND}" -E env --unset=CC --unset=CXX --unset=CMAKE_TOOLCHAIN_FILE
                        "${CMAKE_COMMAND}" -S "${ffx_host_project}" -B "${ffx_host_build}"
                        ${ffx_host_args} -DCMAKE_BUILD_TYPE=Release
                    COMMAND_ERROR_IS_FATAL ANY
                )
                execute_process(
                    COMMAND "${CMAKE_COMMAND}" --build "${ffx_host_build}" --config Release
                    COMMAND_ERROR_IS_FATAL ANY
                )
            endif()
            set(FFX_SC_EXECUTABLE "${ffx_host_compiler}")
        endif()
    endif()
    add_subdirectory("${xray_fsr3_android_SOURCE_DIR}/sdk" "${xray_fsr3_android_BINARY_DIR}")
    xray_fsr_archives(android_arm64 "${xray_fsr3_android_BINARY_DIR}")

    set(CMAKE_UNITY_BUILD "${xray_fsr3_unity_build}")
    unset(xray_fsr3_unity_build)
    # API 26's loader does not export these core Vulkan commands.
    target_compile_definitions(ffx_backend_vk_android_arm64 PRIVATE
        vkGetPhysicalDeviceProperties2=xrayFsrGetPhysicalDeviceProperties2
        vkGetPhysicalDeviceFeatures2=xrayFsrGetPhysicalDeviceFeatures2
        vkWaitSemaphores=xrayFsrWaitSemaphores
        vkGetSemaphoreCounterValue=xrayFsrGetSemaphoreCounterValue
    )
endif()
