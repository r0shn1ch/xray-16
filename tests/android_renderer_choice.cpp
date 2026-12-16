#include "src/Layers/xrRenderPC_GL/AndroidVertexOutputs.h"
#include "src/xrEngine/AndroidRendererChoice.h"
#include <cassert>

int main()
{
    using xray::render::AndroidRendererChoice;
    using xray::render::choose_android_renderer;
    assert(choose_android_renderer("-renderer-vulkan", true) == AndroidRendererChoice::Vulkan);
    assert(choose_android_renderer("-renderer-vulkan", false) == AndroidRendererChoice::VulkanUnavailable);
    assert(choose_android_renderer("-renderer-auto", true) == AndroidRendererChoice::GLES);
    assert(choose_android_renderer("-renderer-auto", false) == AndroidRendererChoice::GLES);
    assert(choose_android_renderer("-renderer-gles", true) == AndroidRendererChoice::GLES);
    assert(choose_android_renderer("", false) == AndroidRendererChoice::Configured);
    assert(choose_android_renderer(nullptr, true) == AndroidRendererChoice::Configured);
    assert(choose_android_renderer("-renderer-vulkan-smoke", true) == AndroidRendererChoice::Configured);
    assert(choose_android_renderer("-renderer-vulkan-invalid", true) == AndroidRendererChoice::Configured);
    assert(choose_android_renderer("\"path containing -renderer-vulkan value\"", true) == AndroidRendererChoice::Configured);
    assert(choose_android_renderer("-unique_logs\t-renderer-vulkan\n-nosplash", true) == AndroidRendererChoice::Vulkan);
    assert(!xray::render::android_native_splash_allowed("-renderer-vulkan"));
    assert(xray::render::android_native_splash_allowed("-renderer-auto"));
    assert(!xray::render::android_native_splash_allowed("-renderer-gles -nosplash"));
    assert(xray::render::android_native_splash_allowed("-renderer-gles"));

    using xray::render::gles::implicit_vertex_block_size;
    constexpr std::string_view position = "out gl_PerVertex { vec4 gl_Position; };";
    constexpr std::string_view volume = "out gl_PerVertex\r\n{\n vec4 gl_Position;\n float gl_ClipDistance[6];\n};";
    assert(implicit_vertex_block_size(position, false) == position.size());
    assert(implicit_vertex_block_size(volume, true) == volume.size());
    assert(implicit_vertex_block_size(volume, false) == 0);
    assert(implicit_vertex_block_size("out gl_PerVertex {vec4 gl_Position; float gl_PointSize;};", true) == 0);
    assert(implicit_vertex_block_size("out gl_PerVertex {vec4 gl_Position;", false) == 0);
    assert(implicit_vertex_block_size("out vec4 color;", false) == 0);
}
