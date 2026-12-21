# Apply to both fresh and previously populated copies of the pinned SDK.
function(xray_fix_fsr_swapchain sdk)
    set(prefix "${sdk}/src/backends/vk/FrameInterpolationSwapchain/FrameInterpolationSwapchainVK")
    file(READ "${prefix}.cpp" original)
    set(source "${original}")
    if(NOT source MATCHES "xrayReleaseComposition")
        # The second branch repeats the present queue test and leaves the
        # destination family at VK_QUEUE_FAMILY_IGNORED for game composition.
        string(REPLACE "else if (presentInfo.compositionMode == FGSwapchainCompositionMode::eComposeOnPresentQueue)\n            {\n                compositionQueueFamily = presentInfo.gameQueue.familyIndex;"
            "else if (presentInfo.compositionMode == FGSwapchainCompositionMode::eComposeOnGameQueue)\n            {\n                compositionQueueFamily = presentInfo.gameQueue.familyIndex;"
            source "${source}")
        # These semaphores were already created for every slot at startup.
        string(FIND "${source}" "// create the semaphore for each image to wait on" begin)
        string(FIND "${source}" "// create the fake backbuffer images" end)
        if(begin LESS 0 OR end LESS_EQUAL begin)
            message(FATAL_ERROR "Review FidelityFX swapchain semaphore allocation")
        endif()
        string(SUBSTRING "${source}" 0 ${begin} before)
        string(SUBSTRING "${source}" ${end} -1 after)
        set(source "${before}${after}")
        string(REPLACE "    // destroy semaphores\n    destroySemaphore(presentInfo.gameSemaphore);"
            "    extern void xrayReleaseComposition(VkDevice, const VkAllocationCallbacks*);\n    xrayReleaseComposition(device, pAllocator);\n    destroySemaphore(presentInfo.gameSemaphore);"
            source "${source}")
        if(NOT source MATCHES "xrayReleaseComposition" OR NOT source MATCHES "eComposeOnGameQueue[)]\n +[{]\n +compositionQueueFamily = presentInfo.gameQueue")
            message(FATAL_ERROR "Review FidelityFX Vulkan ownership transfers and teardown")
        endif()
        file(WRITE "${prefix}.cpp" "${source}")
    endif()
    foreach(part UiComposition DebugPacing)
        set(path "${prefix}_${part}.cpp")
        file(READ "${path}" original)
        string(REGEX REPLACE "rasterizationStateCreateInfo.lineWidth += 0.0f;"
            "rasterizationStateCreateInfo.lineWidth = 1.0f;" source "${original}")
        if(part STREQUAL "UiComposition" AND NOT source MATCHES "xrayReleaseComposition")
            # The pool was created without FREE_DESCRIPTOR_SET. Destroying
            # the pool releases all its sets. No other owner retains them.
            string(REPLACE "vkFreeDescriptorSets(s_uiCompositionDevice, s_uiCompositionDescriptorPool, 1, &s_uiCompositionDescriptorSets[i]);"
                "" source "${source}")
            string(APPEND source [=[

void xrayReleaseComposition(VkDevice device, const VkAllocationCallbacks* allocator)
{
    if (device != s_uiCompositionDevice)
        return;
    releaseUiBlitGpuResources(allocator);
    s_uiCompositionDevice = VK_NULL_HANDLE;
    s_uiCompositionAttachmentFormat = VK_FORMAT_UNDEFINED;
    s_uiCompositionDescriptorSetIndex = 0;
}
]=])
        endif()
        if(NOT original STREQUAL source)
            file(WRITE "${path}" "${source}")
        endif()
    endforeach()
endfunction()
