include(FetchContent)

# The renderer uses the header directly. The dependency's CMake project builds its demo.
FetchContent_Declare(xray_bcdec
    URL https://codeload.github.com/iOrange/bcdec/tar.gz/80859ed3b7afb1c527a2a99d70c61457bea72d0c
    URL_HASH SHA256=c54b589fd1db768994c8bb4bbe9dbd658fb9401ce56cb7a1c544cb1ca2c0a033
    SOURCE_SUBDIR include
)
FetchContent_MakeAvailable(xray_bcdec)

set(MESHOPT_BUILD_DEMO OFF CACHE BOOL "Build the meshoptimizer demo" FORCE)
set(MESHOPT_BUILD_GLTFPACK OFF CACHE BOOL "Build meshoptimizer gltfpack" FORCE)
set(MESHOPT_BUILD_SHARED_LIBS OFF CACHE BOOL "Build meshoptimizer as a static library" FORCE)
set(MESHOPT_INSTALL OFF CACHE BOOL "Install meshoptimizer" FORCE)
FetchContent_Declare(xray_meshoptimizer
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
    "-Drepository=https://github.com/Snowapril/fsr3-android.git"
    "-Drevision=3a369b3d2d3734de0f6e7aa84084879fe7f70535"
    "${xray_fsr3_selection}"
    -P "${CMAKE_CURRENT_LIST_DIR}/FetchGitTree.cmake"
)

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
        PATCH_COMMAND "${CMAKE_COMMAND}" "-Dsdk=<SOURCE_DIR>/sdk"
            -P "${CMAKE_CURRENT_LIST_DIR}/FixFsrLumaHistory.cmake"
        SOURCE_SUBDIR sdk
    )
    # SDK archives include shared utility sources. Keep them in separate
    # objects so the linker can pull a single definition of each utility.
    set(xray_fsr3_unity_build "${CMAKE_UNITY_BUILD}")
    set(CMAKE_UNITY_BUILD OFF)
    FetchContent_MakeAvailable(xray_fsr3_windows)
    xray_fix_fsr_swapchain("${xray_fsr3_windows_SOURCE_DIR}/sdk")
    set(CMAKE_UNITY_BUILD "${xray_fsr3_unity_build}")
    unset(xray_fsr3_unity_build)
    if (xray_fsr3_multi_config)
        unset(CMAKE_PROJECT_FidelityFX-SDK_VK_x64_INCLUDE)
    endif()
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
    set(xray_fsr3_android_subdir sdk)
    if (NOT CMAKE_HOST_WIN32 OR ANDROID_ABI STREQUAL "armeabi-v7a")
        set(xray_fsr3_android_subdir host-tool-configuration)
    endif()
    FetchContent_Declare(xray_fsr3_android
        ${xray_fsr3_source}
        DOWNLOAD_COMMAND ${xray_fsr3_fetch}
        PATCH_COMMAND "${CMAKE_COMMAND}" "-Dsdk=<SOURCE_DIR>/sdk"
            -P "${CMAKE_CURRENT_LIST_DIR}/FixFsrLumaHistory.cmake"
        SOURCE_SUBDIR "${xray_fsr3_android_subdir}"
    )
    set(xray_fsr3_unity_build "${CMAKE_UNITY_BUILD}")
    set(CMAKE_UNITY_BUILD OFF)
    FetchContent_MakeAvailable(xray_fsr3_android)
    if (ANDROID_ABI STREQUAL "armeabi-v7a")
        xray_prepare_armv7(xray_fsr3_android sdk "/sdk")
    endif()
    xray_fix_fsr_swapchain("${xray_fsr3_android_SOURCE_DIR}/sdk")
    if (NOT CMAKE_HOST_WIN32)
        if (NOT FFX_SC_EXECUTABLE)
            find_program(FFX_SC_EXECUTABLE NAMES FidelityFX_SC NO_CMAKE_FIND_ROOT_PATH)
        endif()
        if (NOT FFX_SC_EXECUTABLE)
            set(ffx_host_source "${xray_fsr3_android_SOURCE_DIR}/sdk/tools/ffx_shader_compiler")
            set(ffx_host_build "${xray_fsr3_android_BINARY_DIR}/host-shader-compiler")
            set(ffx_host_compiler "${ffx_host_source}/bin/FidelityFX_SC")
            if (NOT EXISTS "${ffx_host_compiler}")
                execute_process(
                    COMMAND "${CMAKE_COMMAND}" -E env --unset=CC --unset=CXX --unset=CMAKE_TOOLCHAIN_FILE
                        "${CMAKE_COMMAND}" -S "${ffx_host_source}" -B "${ffx_host_build}"
                        -DFFX_SC_GLSL_ONLY=ON -DCMAKE_BUILD_TYPE=Release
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
    if (NOT CMAKE_HOST_WIN32 OR ANDROID_ABI STREQUAL "armeabi-v7a")
        add_subdirectory("${xray_fsr3_android_SOURCE_DIR}/sdk" "${xray_fsr3_android_BINARY_DIR}")
    endif()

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
