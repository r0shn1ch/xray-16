include(AndroidVulkan32)

function(xray_fsr_shaders sdk)
    # Ninja needs the generated headers only. Keep parallelism under the build tool's job limit.
    set(script "${sdk}/include/FidelityFX/gpu/CMakeCompileShaders.txt")
    xray_replace_in("${script}" "list(APPEND PERMUTATION_OUTPUTS " "list(APPEND compiled_files ")
    xray_replace_in("${script}" "set(\${PERMUTATION_OUTPUTS} \${PERMUTATION_OUTPUTS} PARENT_SCOPE)"
        "set(\${PERMUTATION_OUTPUTS} \${compiled_files} PARENT_SCOPE)")
    xray_replace_in("${script}" "COMMAND \${EXECUTABLE} \${FFX_GDK_OPTION}"
        "COMMAND \${EXECUTABLE} -num-threads=1 \${FFX_GDK_OPTION}")
endfunction()

function(xray_prepare_android_fsr sdk)
    set(project "${sdk}/CMakeLists.txt")
    xray_replace_in("${project}" "\nif(CMAKE_GENERATOR_PLATFORM STREQUAL \"Gaming.Xbox.Scarlett.x64\")"
        "\nif(ANDROID)\n    set(BIN_OUTPUT \"\${CMAKE_CURRENT_BINARY_DIR}\")\n    set(FFX_PLATFORM_NAME android_arm64)\n    set(FFX_API_VK ON)\nelseif(CMAKE_GENERATOR_PLATFORM STREQUAL \"Gaming.Xbox.Scarlett.x64\")")
    xray_replace_in("${project}" "if (FFX_API_BACKEND STREQUAL VK_X64)\n\tadd_subdirectory"
        "if (ANDROID)\n\tadd_subdirectory")
    if(NOT CMAKE_HOST_WIN32)
        xray_replace_in("${project}" "set(FFX_SC_EXECUTABLE \${CMAKE_CURRENT_SOURCE_DIR}/tools/binary_store/FidelityFX_SC.exe)" "")
    endif()

    # Android uses 32-bit wchar_t for the context's resource names.
    xray_replace_in("${sdk}/include/FidelityFX/host/ffx_types.h"
        "FFX_SDK_DEFAULT_CONTEXT_SIZE (1024 * 128)" "FFX_SDK_DEFAULT_CONTEXT_SIZE (1024 * 256)")
    xray_replace_in("${sdk}/src/shared/ffx_message.cpp" "FFX_UNUSED(" "(void)(")

    set(fi "${sdk}/src/backends/vk/FrameInterpolationSwapchain/FrameInterpolationSwapchainVK")
    foreach(header "${fi}.h" "${fi}_Helpers.h")
        xray_replace_in("${header}" "#include <Windows.h>" "#include \"FfxSync.h\"")
        xray_replace_in("${header}" "#include <synchapi.h>" "")
    endforeach()
    xray_replace_in("${fi}.cpp" "static_cast<FfxWaitCallbackFunc>" "reinterpret_cast<FfxWaitCallbackFunc>")
    xray_replace_in("${fi}.cpp" "presenter->presentQueue.submit(VK_NULL_HANDLE, toWait, SubmissionSemaphores());"
        "{ SubmissionSemaphores toSignal; presenter->presentQueue.submit(VK_NULL_HANDLE, toWait, toSignal); }")
    xray_replace_in("${fi}.cpp" "res = presentInfo.gameQueue.submit(VK_NULL_HANDLE, toWait, SubmissionSemaphores());"
        "{ SubmissionSemaphores toSignal; res = presentInfo.gameQueue.submit(VK_NULL_HANDLE, toWait, toSignal); }")
    file(READ "${fi}.cpp" source)
    if(source MATCHES "VkSurfaceFullScreenExclusiveWin32InfoEXT")
        string(FIND "${source}" "        case VK_STRUCTURE_TYPE_SURFACE_FULL_SCREEN_EXCLUSIVE_INFO_EXT:" first)
        string(FIND "${source}" "        case VK_STRUCTURE_TYPE_SWAPCHAIN_COUNTER_CREATE_INFO_EXT:" last)
        if(first LESS 0 OR last LESS_EQUAL first)
            message(FATAL_ERROR "Review FidelityFX Win32 swapchain extensions")
        endif()
        string(SUBSTRING "${source}" 0 ${first} before)
        string(SUBSTRING "${source}" ${last} -1 after)
        string(REGEX REPLACE "    VkSurfaceFullScreenExclusive(Win32)?InfoEXT[^\n]*\n" "" source "${before}${after}")
        string(REGEX REPLACE " *SetThreadPriority\\([^\n]*\n" "" source "${source}")
        string(REGEX REPLACE "CreateEvent\\(NULL, FALSE, (TRUE|FALSE), [^\n;]*;" "CreateEvent(\\1);" source "${source}")
        string(REPLACE "CreateEvent(FALSE)" "CreateEvent(false)" source "${source}")
        string(REPLACE "CreateEvent(TRUE)" "CreateEvent(true)" source "${source}")
        file(WRITE "${fi}.cpp" "${source}")
    endif()
endfunction()
