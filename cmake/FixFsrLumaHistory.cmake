# The pinned Vulkan SDK allocates both luma history images as RGBA16F.
# A storage image declaration must match the view format exactly.
set(callbacks "${sdk}/include/FidelityFX/gpu/fsr3upscaler/ffx_fsr3upscaler_callbacks_glsl.h")
set(shader "${sdk}/src/backends/vk/shaders/fsr3upscaler/ffx_fsr3upscaler_luma_instability_pass.glsl")
file(READ "${callbacks}" source)
set(expected "FSR3UPSCALER_BIND_UAV_LUMA_HISTORY, rgba16f)")
string(REPLACE "FSR3UPSCALER_BIND_UAV_LUMA_HISTORY, rgba8)" "${expected}" patched "${source}")
string(FIND "${patched}" "${expected}" found)
if(found EQUAL -1)
    message(FATAL_ERROR "Review the FidelityFX Vulkan luma history format for this SDK revision")
endif()
if(NOT source STREQUAL patched)
    file(WRITE "${callbacks}" "${patched}")
    # Visual Studio tracks the top-level shader but may miss included GLSL.
    file(TOUCH_NOCREATE "${shader}")
endif()
