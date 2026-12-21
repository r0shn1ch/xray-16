#include "xrEngine/stdafx.h"
#include "GameTextureFactory.h"
#include "ForwardProjection.h"
#include "MaterialTextureRequests.h"
#include "xrCommon/xr_vector.h"

#include "ScenePass.h"
#include "TextureQuality.h"
#include "VulkanSettings.h"
#include "VulkanHardware.h"
#include <charconv>
#include <cstdlib>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <chrono>

namespace xray::render::vulkan
{
namespace
{
std::string trim_texture_name(const std::string &name)
{
    const size_t first = name.find_first_not_of(" \t");
    if (first == std::string::npos)
        return {};
    const size_t last = name.find_last_not_of(" \t");
    return name.substr(first, last - first + 1);
}

void resolve_texture_quality(const std::string &name, bool quality_managed, uint32_t &maximum_dimension,
                             unsigned &mip_skip)
{
    maximum_dimension = 0;
    mip_skip = 0;
    if (!quality_managed)
        return;
    maximum_dimension = render_quality(quality_preset).texture_limit;
    if constexpr (sizeof(void*) == 4)
    {
        // Leave address space for level geometry and driver mappings.
        const auto limit = RenderQualities.front().texture_limit / 2;
        maximum_dimension = maximum_dimension ? std::min(maximum_dimension, limit) : limit;
    }
    bool reduce_first = false;
    if (pSettings && pSettings->section_exist("reduce_lod_texture_list"))
        for (const auto &entry : pSettings->r_section("reduce_lod_texture_list").Data)
            if (name.find(entry.first.c_str()) != std::string::npos)
            {
                reduce_first = true;
                break;
            }
    mip_skip = world_texture_mip_skip(psTextureLOD, reduce_first);
}
} // namespace
bool GameTextureFactory::retirement_idle() const
{
    if (retirement_safe_)
        return true;
    const auto result = wait_idle_(device_);
    return result == VK_SUCCESS || result == VK_ERROR_DEVICE_LOST;
}

bool GameTextureFactory::initialize(VkDevice device, VkQueue queue, VkCommandPool pool,
                                    const VkPhysicalDeviceMemoryProperties &memory, bool bc_supported,
                                    const VkPhysicalDeviceFeatures &features,
                                    const VkPhysicalDeviceProperties &properties, float requested_anisotropy,
                                    const TextureUploadDispatch &dispatch, PFN_vkCreateSampler create_sampler,
                                    PFN_vkDestroySampler destroy_sampler, PFN_vkDeviceWaitIdle wait_idle,
                                    std::string &error)
{
    destroy();
    if (!device || !queue || !pool || !create_sampler || !destroy_sampler || !wait_idle || !dispatch.create_image ||
        !dispatch.get_image_memory_requirements ||
        !dispatch.create_buffer || !dispatch.queue_submit || !dispatch.destroy_image || !dispatch.destroy_image_view ||
        !dispatch.free_memory || !dispatch.wait_for_fences || !dispatch.free_command_buffers ||
        !dispatch.reset_command_buffer || !dispatch.reset_fences)
    {
        error = "game texture factory needs a Vulkan device and upload procedures";
        return false;
    }
    device_ = device;
    queue_ = queue;
    pool_ = pool;
    memory_ = memory;
    bc_supported_ = bc_supported;
    dispatch_ = dispatch;
#if defined(XR_PLATFORM_ANDROID)
    dispatch_.staging_cache = &staging_cache_;
#endif
    // Preserve the Adreno no-barrier workaround, but wait once per batch.
    dispatch_.defer_fence_wait = dispatch_.fence_after_copy;
    create_sampler_ = create_sampler;
    destroy_sampler_ = destroy_sampler;
    wait_idle_ = wait_idle;
    sampler_anisotropy_supported_ = features.samplerAnisotropy && properties.limits.maxSamplerAnisotropy > 1.f;
    max_sampler_anisotropy_ = std::max(1.f, properties.limits.maxSamplerAnisotropy);
    max_sampler_lod_bias_ = std::max(0.f, properties.limits.maxSamplerLodBias);
    VkSamplerCreateInfo info{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    info.magFilter = info.minFilter = VK_FILTER_LINEAR;
    info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    info.addressModeU = info.addressModeV = info.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    info.maxLod = VK_LOD_CLAMP_NONE;
    info.maxAnisotropy = 1.f;
    active_anisotropy_ = sampler_anisotropy_supported_ ?
        std::clamp(requested_anisotropy, 1.f, max_sampler_anisotropy_) : 1.f;
    active_mip_bias_ = std::clamp(texture_mip_bias, -max_sampler_lod_bias_, max_sampler_lod_bias_);
    active_texture_lod_ = psTextureLOD;
    active_quality_preset_ = quality_preset;
    info.mipLodBias = active_mip_bias_;
    if (active_anisotropy_ > 1.f)
    {
        info.anisotropyEnable = VK_TRUE;
        info.maxAnisotropy = active_anisotropy_;
    }
    if (create_sampler(device_, &info, nullptr, &sampler_) != VK_SUCCESS)
    {
        error = "could not create game texture sampler";
        destroy();
        return false;
    }
    if (vulkan_detailed_diagnostics())
        Msg("[renderer-vulkan] texture.sampler anisotropy=%.1f enabled=%u", active_anisotropy_, info.anisotropyEnable);
    info.addressModeU = info.addressModeV = info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    info.anisotropyEnable = VK_FALSE;
    info.maxAnisotropy = 1.f;
    info.mipLodBias = 0.f;
    if (create_sampler(device_, &info, nullptr, &ui_sampler_) != VK_SUCCESS)
    {
        error = "could not create UI texture sampler";
        destroy();
        return false;
    }
    info.maxLod = 0.f;
    if (create_sampler(device_, &info, nullptr, &lightmap_sampler_) != VK_SUCCESS)
    {
        error = "could not create lightmap sampler";
        destroy();
        return false;
    }
    error.clear();
    return true;
}

void GameTextureFactory::rebind_surface_materials()
{
    for (auto& [name, pair] : lightmapped_)
        pair.pass->update_lightmapped_material(pair.set, pair.diffuse->texture.view,
            pair.lightmap->texture.view, sampler_, lightmap_sampler_);
    for (auto& [name, item] : terrain_)
    {
        const bool complete = item.count == SurfaceMaterialTextureCount;
        const auto material_sampler = item.clamp ? ui_sampler_ : sampler_;
        std::array<VkImageView, SurfaceMaterialTextureCount> views;
        if (!complete) views.fill(item.assets[0]->texture.view);
        for (size_t i = 0; i < (complete ? views.size() : SurfaceMaterialBaseTextureCount); ++i)
            views[i] = item.assets[i]->texture.view;
        item.pass->update_surface_material(item.set, views, material_sampler, lightmap_sampler_,
            complete ? material_sampler : sampler_);
    }
}

bool GameTextureFactory::update_sampler_settings(float requested_anisotropy, float requested_mip_bias,
                                                 std::string &error,
                                                 const std::function<void()> &before_rebind,
                                                 const std::function<void()> &after_rebind)
{
    if (!device_ || !create_sampler_ || !destroy_sampler_ || !sampler_ || !wait_idle_)
    {
        error = "Vulkan texture sampler update needs an initialized factory";
        return false;
    }
    const float anisotropy = sampler_anisotropy_supported_ ?
        std::clamp(requested_anisotropy, 1.f, max_sampler_anisotropy_) : 1.f;
    const float mip_bias = std::clamp(requested_mip_bias, -max_sampler_lod_bias_, max_sampler_lod_bias_);
    if (anisotropy == active_anisotropy_ && mip_bias == active_mip_bias_)
    {
        error.clear();
        return true;
    }

    VkSamplerCreateInfo info{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    info.magFilter = info.minFilter = VK_FILTER_LINEAR;
    info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    info.addressModeU = info.addressModeV = info.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    info.maxLod = VK_LOD_CLAMP_NONE;
    info.maxAnisotropy = 1.f;
    info.mipLodBias = mip_bias;
    if (anisotropy > 1.f)
    {
        info.anisotropyEnable = VK_TRUE;
        info.maxAnisotropy = anisotropy;
    }
    VkSampler replacement{};
    if (create_sampler_(device_, &info, nullptr, &replacement) != VK_SUCCESS)
    {
        error = "could not create updated game texture sampler";
        return false;
    }
    if (wait_idle_(device_) != VK_SUCCESS || !finish_uploads())
    {
        destroy_sampler_(device_, replacement, nullptr);
        error = "Vulkan texture sampler update needs idle frames and completed uploads";
        return false;
    }

    if (before_rebind)
        before_rebind();

    const VkSampler previous = sampler_;
    sampler_ = replacement;
    active_anisotropy_ = anisotropy;
    active_mip_bias_ = mip_bias;

    for (auto &[path, asset] : assets_)
    {
        if (asset.material_set && asset.material_pass)
            asset.material_pass->update_material(asset.material_set, asset.texture.view, sampler_);
        if (asset.wrap_ui_set && asset.ui_pass)
            asset.ui_pass->update_ui_texture_set(asset.wrap_ui_set, asset.texture.view, sampler_);
    }
    rebind_surface_materials();

    if (after_rebind)
        after_rebind();
    destroy_sampler_(device_, previous, nullptr);
    if (vulkan_detailed_diagnostics())
        Msg("[renderer-vulkan] texture.sampler anisotropy=%.1f enabled=%u", active_anisotropy_, info.anisotropyEnable);
    error.clear();
    return true;
}

void GameTextureFactory::request(const UploadedTexture& texture, TextureConsumer consumer,
    VkPipelineStageFlags stages, bool required)
{
    for (auto& upload : pending_)
        if (upload.matches(texture))
        {
            upload.request(consumer, stages, required);
            break;
        }
}

static bool resolve_dds(const std::string& name, bool preserve_resolution, bool force_linear,
    DdsSource& source, std::string& error)
{
    std::string normalized = name;
    // Particle and UI definitions commonly retain the source extension while
    // the mounted game texture was converted to DDS.
    if (normalized.size() >= 4)
    {
        std::string extension = normalized.substr(normalized.size() - 4);
        std::transform(extension.begin(), extension.end(), extension.begin(),
                       [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
        if (extension == ".dds" || extension == ".bmp" || extension == ".tga" || extension == ".png")
            normalized.resize(normalized.size() - 4);
    }
    string_path path;
    if (!FS.exist(path, "$level$", normalized.c_str(), ".dds") &&
        !FS.exist(path, "$game_saves$", normalized.c_str(), ".dds") &&
        !FS.exist(path, "$game_textures$", normalized.c_str(), ".dds"))
    {
        const auto ends_with = [&normalized](const char *suffix) {
            const size_t length = std::strlen(suffix);
            return normalized.size() >= length && normalized.compare(normalized.size() - length, length, suffix) == 0;
        };
        const char *fallback = ends_with("_bump#") ? "ed\\ed_dummy_bump#" :
            ends_with("_bump") ? "ed\\ed_dummy_bump" : nullptr;
        if (!fallback || !FS.exist(path, "$game_textures$", fallback, ".dds"))
        {
            error = "game DDS not found: " + normalized;
            return false;
        }
        Msg("[renderer-vulkan] using legacy dummy bump texture '%s' for missing '%s'",
            fallback, normalized.c_str());
        normalized = fallback;
    }
    // An atlas limit applies to the entire sheet, not one tree facet. Keep
    // authored LOD texel density while still selecting mip levels on the GPU.
    const bool quality_managed = !preserve_resolution && world_texture_uses_quality(normalized);
    uint32_t maximum_dimension = 0;
    unsigned mip_skip = 0;
    resolve_texture_quality(normalized, quality_managed, maximum_dimension, mip_skip);
    source = {path, normalized, maximum_dimension, mip_skip, preserve_resolution, force_linear, quality_managed};
    return true;
}

void GameTextureFactory::begin_level_requests(const MaterialTextureRequests& requests)
{
    end_level_requests();
    planned_lod_ = psTextureLOD;
    planned_quality_ = quality_preset;
    for (const auto& request : requests.items())
    {
        DdsSource source;
        std::string ignored;
        // An optional LOD atlas can be absent. Its ordinary material fallback
        // is also in the plan. Required failures are reported by load().
        if (resolve_dds(request.name, request.atlas, request.linear, source, ignored))
            level_sources_.add(request.name, std::move(source));
    }
    if (!level_sources_.sources().empty())
    {
        try { decoder_ = std::make_unique<DdsDecodeWorker>(); }
        catch (const std::system_error&) { return; }
        prefetch_next();
    }
}

void GameTextureFactory::end_level_requests()
{
    // Invalidate all aliases before joining the worker. Its pinned input
    // stays owned until the last byte has been read, including on failure.
    level_sources_.reset();
    decoder_.reset();
    next_source_ = 0;
}

void GameTextureFactory::prefetch_next()
{
    const auto& sources = level_sources_.sources();
    while (decoder_ && next_source_ < sources.size())
    {
        const auto& source = sources[next_source_++];
        if (assets_.find(source.asset_key()) != assets_.end()) continue;
        // Large textures stay on the demand path. Check before opening an
        // archive entry, since opening can itself decompress the whole file.
        const int length = FS.file_length(source.path.c_str());
        if (length <= 0 || !DdsDecodeWorker::fits(size_t(length))) continue;
        IReader* reader = FS.r_open(source.path.c_str());
        if (!reader) continue;
        std::shared_ptr<const void> bytes(reader->pointer(), [reader](const void*) mutable { FS.r_close(reader); });
        if (decoder_->submit({source.job_key(level_sources_.generation()), std::move(bytes),
                reader->length(), bc_supported_, source.limit, source.skip}))
            break;
    }
}

bool GameTextureFactory::load(const std::string &name, Asset *&asset, std::string &error, bool preserve_resolution,
                              bool force_linear)
{
    using Clock = std::chrono::steady_clock;
    static const bool profile_game_stalls = std::strstr(Core.Params, "-profile-game-stalls") != nullptr;
    const auto lookup_begin = profile_game_stalls ? Clock::now() : Clock::time_point{};
    asset = nullptr;
    if (!device_ || !sampler_ || name.empty())
    {
        error = "game texture factory or name is invalid";
        return false;
    }
    if (!level_sources_.sources().empty() && (planned_lod_ != psTextureLOD || planned_quality_ != quality_preset))
        end_level_requests();
    DdsSource fallback;
    const auto* source = level_sources_.find(name, preserve_resolution, force_linear);
    if (!source)
    {
        if (!resolve_dds(name, preserve_resolution, force_linear, fallback, error))
            return false;
        source = &fallback;
    }
    const auto& normalized = source->name;
    const auto* path = source->path.c_str();
    const auto maximum_dimension = source->limit;
    const auto mip_skip = source->skip;
    const auto quality_managed = source->managed;
    auto key = source->asset_key();
    auto existing = assets_.find(key);
    // New consumers (including UI or a cutout) must start at their authored
    // quality even if an earlier world-only lease has already been trimmed.
    const bool full_lease = existing != assets_.end() && existing->second.texture.mips.resident.first >
        existing->second.demand.quality.first;
    if (full_lease)
    {
        key += "|full";
        existing = assets_.find(key);
    }
    if (existing != assets_.end())
    {
        asset = &existing->second;
        error.clear();
        return true;
    }
    const auto load_begin = Clock::now();
    DdsDecodeWorker::Result ready;
    const bool prepared = decoder_ && decoder_->take(source->job_key(level_sources_.generation()), ready);
    IReader *reader = prepared ? nullptr : FS.r_open(path);
    const auto after_open = Clock::now();
    if (!prepared && !reader)
    {
        error = "game DDS cannot be opened: " + normalized;
        return false;
    }
    UploadedTexture texture;
    VkExtent3D extent{};
    uint32_t layers = 1;
    bool cube = false;
    bool volume = false;
    EngineTextureTimings timings;
    timings.upload.detailed = profile_game_stalls;
    bool uploaded = false;
    if (prepared)
    {
        timings.decode_ms = ready.milliseconds;
        if (ready.ok)
        {
            auto& decoded = ready.texture;
            apply_texture_color_space(decoded, force_linear);
            extent = decoded.extent;
            cube = decoded.cube;
            volume = decoded.volume;
            layers = decoded.layers;
            uploaded = upload_texture(device_, queue_, pool_, memory_, dispatch_, decoded, texture,
                pending_, states_, error, &timings.upload);
        }
        else
            error = ready.error.empty() ? "background DDS decode failed" : ready.error;
    }
    else
    {
        uploaded = upload_engine_texture(device_, queue_, pool_, memory_, dispatch_, reader->pointer(), reader->length(),
            bc_supported_, texture, pending_, states_, error, &extent, &cube, maximum_dimension, mip_skip,
            force_linear, &layers, &volume, &timings);
        FS.r_close(reader);
    }
    // Submit the demanded texture first. Its staging resources now belong
    // to pending_, so the decoded payload can be freed before reading ahead.
    if (decoder_)
    {
        ready = {};
        const auto index = level_sources_.index(*source);
        if (prepared || (index < level_sources_.sources().size() && index >= next_source_ &&
                decoder_->discard_ready()))
        {
            next_source_ = std::max(next_source_, index + 1);
            prefetch_next();
        }
    }
    using Milliseconds = std::chrono::duration<double, std::milli>;
    const double elapsed = Milliseconds(Clock::now() - load_begin).count();
    const double lookup = profile_game_stalls ? Milliseconds(load_begin - lookup_begin).count() : 0.;
    if ((vulkan_detailed_diagnostics() && elapsed > 20.) || (profile_game_stalls && elapsed + lookup >= 5.))
    {
        const auto open_ms = Milliseconds(after_open - load_begin).count();
        Msg("[renderer-vulkan] texture.slow name='%s' ms=%.2f limit=%u extent=%ux%u success=%d "
            "open=%.2f decode=%.2f retire=%.2f prepare=%.2f submit=%.2f frame=%u lookup=%.2f", normalized.c_str(), elapsed,
            maximum_dimension, extent.width, extent.height, uploaded, open_ms, timings.decode_ms,
            timings.upload.retire_ms, timings.upload.prepare_ms, timings.upload.submit_ms, Device.dwFrame, lookup);
        if (profile_game_stalls && uploaded)
            Msg("[renderer-vulkan] texture.prepare frame=%u name='%s' staging=%.2f image=%.2f "
                "commands=%.2f view=%.2f fence=%.2f reused=%d write=%.2f cached=%d",
                Device.dwFrame, normalized.c_str(), timings.upload.staging_ms,
                timings.upload.image_ms, timings.upload.commands_ms, timings.upload.view_ms, timings.upload.fence_ms,
                timings.upload.staging_reused, timings.upload.staging_write_ms, timings.upload.staging_preferred_cached);
    }
    if (!uploaded)
    {
        error = "texture '" + normalized + "': " + error;
        Msg("! [renderer-vulkan] texture.decode.failed %s", error.c_str());
        return false;
    }
    auto inserted = assets_.emplace(key, Asset{}).first;
    inserted->second.texture = texture;
    inserted->second.demand.reset(texture.mips.resident);
    if (full_lease || fixed_mip_source(normalized, quality_managed, source->atlas, volume, layers))
        inserted->second.demand.pin();
    inserted->second.cache_key = key;
    inserted->second.source_path = path;
    inserted->second.quality_name = normalized;
    inserted->second.extent = {extent.width, extent.height};
    inserted->second.layers = layers;
    inserted->second.cube = cube;
    inserted->second.volume = volume;
    inserted->second.maximum_dimension = maximum_dimension;
    inserted->second.mip_skip = mip_skip;
    inserted->second.force_linear = force_linear;
    inserted->second.quality_managed = quality_managed;
    inserted->second.bytes = texture.required_bytes;
    asset = &inserted->second;
    return true;
}

void GameTextureFactory::discard_mip_transfer()
{
    auto& candidate = mip_transfer_.candidate;
    if (candidate.image)
    {
        states_.forget_image(candidate.image);
        // A cancelled prefetch must not stall the graphics queue. Transfer
        // ownership to the pending copy until its fence has signalled.
        for (auto& copy : pending_)
            if (copy.matches(candidate))
            {
                copy.cancelled = std::exchange(candidate, {});
                break;
            }
        if (candidate.image) destroy_texture(device_, dispatch_, candidate);
    }
    mip_transfer_ = {};
}

bool GameTextureFactory::publish_visible_mips(FrameContext& frames, DeferredPass& pass,
    const std::function<void(VkImageView, VkImageView)>& update_tables, std::string& error)
{
    auto& transfer = mip_transfer_;
    if (!transfer.ready) return true;
    const auto found = assets_.find(transfer.key);
    if (found == assets_.end() || found->second.texture.generation != transfer.generation ||
        dispatch_.device_lost || !texture_ready_for_publication(transfer.candidate, pending_, transfer.generation))
    {
        discard_mip_transfer();
        return true;
    }
    auto& asset = found->second;
    const auto previous = asset.texture.view;
    const auto next = transfer.candidate.view;
    const auto before = asset.texture.mips.resident.first;
    const auto after = transfer.candidate.mips.resident.first;
    // A UI, projection or environment lease may have arrived during decode.
    // These clients cache raw views outside the material descriptor tables.
    if (!update_tables || asset.ui_refs || asset.wrap_ui_refs || asset.environment_refs ||
        (after > before && (after > asset.demand.trim_first(asset.texture.mips, mip_frame_) ||
            transfer.candidate.required_bytes >= asset.texture.required_bytes)))
    {
        if (after > before && transfer.candidate.required_bytes >= asset.texture.required_bytes)
            asset.failed_mip = after;
        discard_mip_transfer();
        return true;
    }
    if (!frames.wait_for_submitted_frames(error)) return false;
    pass.replace_material_view(previous, next);
    update_tables(previous, next);
    std::swap(asset.texture, transfer.candidate);
    asset.extent = transfer.extent;
    asset.bytes = asset.texture.required_bytes;
    asset.failed_mip = UINT32_MAX;
    states_.forget_image(transfer.candidate.image);
    destroy_texture(device_, dispatch_, transfer.candidate);
    mip_transfer_ = {};
    if (vulkan_detailed_diagnostics() || std::getenv("XRAY_VK_TEXTURE_BUDGET_MB"))
        Msg("[renderer-vulkan] texture.mips published first=%u previous=%u bytes=%llu frame=%u asset=%zu",
            after, before, static_cast<unsigned long long>(asset.bytes), mip_frame_,
            std::hash<std::string>{}(asset.cache_key));
    return true;
}

GameTextureFactory::Asset* GameTextureFactory::trim_candidate(uint32_t frame, const PhysicalDevice& physical)
{
    // An optional texture-only ceiling can be supplied on platforms without
    // driver budgets. By default only actual device-local pressure triggers work.
    static const uint64_t ceiling = []() -> uint64_t {
        const auto* value = std::getenv("XRAY_VK_TEXTURE_BUDGET_MB");
        if (!value) return 0;
        uint64_t mib{};
        const auto* end = value + std::strlen(value);
        const auto parsed = std::from_chars(value, end, mib);
        if (parsed.ec != std::errc{} || parsed.ptr != end || mib > (UINT64_MAX >> 20)) return 0;
        return mib << 20;
    }();
    const auto budget = physical.memory_budget();
    const bool over = ceiling && resident_bytes() > ceiling;
    const auto pressure = [](const HeapBudget& heap) {
        return heap.known() && heap.available() < DdsDecodeWorker::budget;
    };
    if (!over && std::none_of(budget.begin(), budget.end(), pressure)) return nullptr;
    Asset* best = nullptr;
    for (auto& entry : assets_)
    {
        auto& asset = entry.second;
        const auto& texture = asset.texture;
        if (!over && (texture.heap >= budget.size() || !pressure(budget[texture.heap]))) continue;
        // The old allocation remains live during upload. Conservatively allow
        // space for both the smaller image and staging on a shared heap.
        if (texture.heap < budget.size() && budget[texture.heap].known() &&
            asset.bytes > budget[texture.heap].available() / 2) continue;
        const auto first = asset.demand.trim_first(texture.mips, frame);
        if (first <= texture.mips.resident.first || first == asset.failed_mip || asset.source_path.empty() ||
            asset.environment_refs || asset.ui_refs || asset.wrap_ui_refs) continue;
        if (!best || asset.bytes > best->bytes) best = &asset;
    }
    return best;
}

void GameTextureFactory::prefetch_visible_mips(uint32_t frame, const PhysicalDevice& physical)
{
    mip_frame_ = frame;
    auto* wanted = std::exchange(mip_wanted_, nullptr);
    if (!device_ || dispatch_.device_lost || !dispatch_.get_fence_status) return;
    auto& transfer = mip_transfer_;
    if (transfer.generation)
    {
        const auto found = assets_.find(transfer.key);
        auto* asset = found != assets_.end() && found->second.texture.generation == transfer.generation ?
            &found->second : nullptr;
        if (!transfer.candidate.image)
        {
            // Do not let speculative work enter upload_texture's blocking
            // staging-budget path while required transfers are in flight.
            if (!pending_.empty())
            {
                retire_completed_uploads();
                if (dispatch_.device_lost || !pending_.empty()) return;
            }
            DdsDecodeWorker::Result result;
            if (!mip_decoder_->take(transfer.key, result, false)) return;
            if (!asset)
            {
                discard_mip_transfer();
                return;
            }
            auto& decoded = result.texture;
            const auto& chain = asset->texture.mips;
            std::string error;
            if (!result.ok || decoded.first_mip != transfer.first ||
                decoded.source_width != chain.width || decoded.source_height != chain.height ||
                decoded.first_mip + decoded.mip_levels != chain.resident.end ||
                decoded.cube || decoded.volume || decoded.layers != 1)
            {
                asset->failed_mip = transfer.first;
                discard_mip_transfer();
                return;
            }
            if (transfer.first > chain.resident.first &&
                transfer.first > asset->demand.trim_first(chain, frame))
            {
                discard_mip_transfer();
                return;
            }
            apply_texture_color_space(decoded, asset->force_linear);
            transfer.extent = {decoded.extent.width, decoded.extent.height};
            if (!upload_texture(device_, queue_, pool_, memory_, dispatch_, decoded, transfer.candidate,
                    pending_, states_, error))
            {
                asset->failed_mip = transfer.first;
                discard_mip_transfer();
            }
            return;
        }
        if (!asset)
        {
            discard_mip_transfer();
            return;
        }
        if (!transfer.ready)
        {
            retire_completed_uploads();
            transfer.ready = !dispatch_.device_lost &&
                texture_ready_for_publication(transfer.candidate, pending_, transfer.generation);
        }
        return;
    }

    if (wanted && wanted->demand.frame != frame) wanted = nullptr;
    const bool trimming = !wanted;
    if (trimming && frame % MipDemand::Window == 0)
        wanted = trim_candidate(frame, physical);
    if (!wanted || wanted->source_path.empty()) return;
    const auto first = trimming ? wanted->demand.trim_first(wanted->texture.mips, frame) :
        wanted->demand.prefetch_first(wanted->texture.mips);
    if (first == wanted->texture.mips.resident.first || first == wanted->failed_mip) return;
    const int length = FS.file_length(wanted->source_path.c_str());
    if (length <= 0 || !DdsDecodeWorker::fits(size_t(length)))
    {
        wanted->failed_mip = first;
        return;
    }
    if (!mip_decoder_)
    {
        try { mip_decoder_ = std::make_unique<DdsDecodeWorker>(); }
        catch (const std::system_error&) { return; }
    }
    IReader* reader = FS.r_open(wanted->source_path.c_str());
    if (!reader)
    {
        wanted->failed_mip = first;
        return;
    }
    std::shared_ptr<const void> bytes(reader->pointer(), [reader](const void*) mutable { FS.r_close(reader); });
    if (mip_decoder_->submit({wanted->cache_key, std::move(bytes), reader->length(), bc_supported_,
            wanted->maximum_dimension, first}))
    {
        transfer.key = wanted->cache_key;
        transfer.generation = wanted->texture.generation;
        transfer.first = first;
    }
}

void GameTextureFactory::report_mip_demand(uint32_t frame) const
{
    unsigned visible = 0, finer = 0, coarser = 0, pinned = 0;
    for (const auto& entry : assets_)
    {
        const auto& asset = entry.second;
        if (!asset.demand.roles || asset.demand.frame != frame) continue;
        ++visible;
        pinned += asset.demand.pinned;
        finer += asset.demand.requested.first < asset.texture.mips.resident.first;
        coarser += asset.demand.requested.first > asset.texture.mips.resident.first;
    }
    Msg("[renderer-vulkan] texture.mips frame=%u visible=%u finer=%u coarser=%u pinned=%u",
        frame, visible, finer, coarser, pinned);
}

void GameTextureFactory::track_material(const TerrainMaterial& material)
{
    auto& bindings = mip_bindings_[material.set];
    for (size_t i = 0; i < material.count; ++i)
    {
        auto* asset = material.assets[i];
        // Unused surface slots alias the base texture. Count each real
        // asset once per descriptor, just like the material reference lease.
        if (!asset || std::find(material.assets.begin(), material.assets.begin() + i, asset) !=
                material.assets.begin() + i) continue;
        bindings.push_back({asset, i == 0 ? MipRole::Color : i == 1 ? MipRole::Lightmap : MipRole::Surface});
    }
}

void GameTextureFactory::pin_material(VkDescriptorSet set)
{
    const auto found = mip_bindings_.find(set);
    if (found == mip_bindings_.end()) return;
    for (const auto& binding : found->second)
        binding.asset->demand.pin();
}

void GameTextureFactory::visible_material(VkDescriptorSet set, uint32_t frame, uint32_t pixels, bool fixed)
{
    if (!pixels) return;
    const auto found = mip_bindings_.find(set);
    if (found == mip_bindings_.end()) return;
    for (const auto& binding : found->second)
    {
        auto& asset = *binding.asset;
        asset.demand.include(asset.texture.mips, frame, pixels,
            fixed || !asset.quality_managed ? MipRole::Fixed : binding.role);
        if (asset.texture.mips.resident.first <= asset.demand.quality.first) continue;
        const auto first = asset.demand.prefetch_first(asset.texture.mips);
        if (first < asset.texture.mips.resident.first && first != asset.failed_mip &&
            (!mip_wanted_ || mip_wanted_->demand.frame != frame || asset.demand.pixels > mip_wanted_->demand.pixels))
            mip_wanted_ = &asset;
    }
}

bool GameTextureFactory::material(const std::string &texture_list, DeferredPass &pass, VkDescriptorSet &result,
                                  std::string &error, bool clamp, bool preserve_resolution)
{
    result = VK_NULL_HANDLE;
    const size_t comma = texture_list.find(',');
    std::string diffuse = texture_list.substr(0, comma);
    while (!diffuse.empty() && std::isspace(static_cast<unsigned char>(diffuse.back())))
        diffuse.pop_back();
    const size_t first = diffuse.find_first_not_of(" \t");
    if (first != std::string::npos)
        diffuse.erase(0, first);
    Asset *asset;
    if (!load(diffuse, asset, error, preserve_resolution))
        return false;
    if (asset->volume || asset->cube || asset->layers != 1)
    {
        error = "base texture slot 0 requires 2D DDS: " + diffuse;
        return false;
    }
    VkDescriptorSet &set = clamp ? asset->clamp_material_set : asset->material_set;
    if (!set && !pass.material(asset->texture.view, clamp ? ui_sampler_ : sampler_, set, error))
    {
        evict_if_unused(asset->cache_key);
        return false;
    }
    R_ASSERT2(!asset->material_pass || asset->material_pass == &pass,
              "Vulkan material descriptor belongs to a different pass");
    request(asset->texture, TextureConsumer::Material, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, false);
    asset->material_pass = &pass;
    if (!(clamp ? asset->clamp_material_refs : asset->material_refs))
        mip_bindings_[set] = {{asset, MipRole::Color}};
    ++(clamp ? asset->clamp_material_refs : asset->material_refs);
    result = set;
    error.clear();
    return true;
}

bool GameTextureFactory::lightmapped_material(const std::string &diffuse_name, const std::string &lightmap_name,
                                              DeferredPass &pass, VkDescriptorSet &result, std::string &error, bool atlas)
{
    result = VK_NULL_HANDLE;
    const auto trim = [](std::string text) {
        const size_t first = text.find_first_not_of(" \t");
        if (first == std::string::npos)
            return std::string{};
        const size_t last = text.find_last_not_of(" \t");
        return text.substr(first, last - first + 1);
    };
    Asset *diffuse = nullptr;
    Asset *lightmap = nullptr;
    if (!load(trim(diffuse_name), diffuse, error, atlas) || !load(trim(lightmap_name), lightmap, error, atlas))
        return false;
    if (diffuse->volume || diffuse->cube || diffuse->layers != 1 ||
        lightmap->volume || lightmap->cube || lightmap->layers != 1)
    {
        const bool invalid_diffuse = diffuse->volume || diffuse->cube || diffuse->layers != 1;
        error = std::string("lightmapped texture slot ") +
                (invalid_diffuse ? "0 (base): " + diffuse_name : "1 (lightmap): " + lightmap_name) + " requires 2D DDS";
        return false;
    }
    std::string key = diffuse->cache_key;
    key.push_back('\0');
    key += lightmap->cache_key;
    auto found = lightmapped_.find(key);
    if (found == lightmapped_.end())
    {
        VkDescriptorSet descriptor{};
        if (!pass.lightmapped_material(diffuse->texture.view, lightmap->texture.view, sampler_, descriptor, error,
                                       lightmap_sampler_))
            return false;
        LightmappedMaterial pair;
        pair.set = descriptor;
        pair.diffuse = diffuse;
        pair.lightmap = lightmap;
        pair.pass = &pass;
        pair.diffuse_path = diffuse->cache_key;
        pair.lightmap_path = lightmap->cache_key;
        mip_bindings_[pair.set] = {{pair.diffuse, MipRole::Color}, {pair.lightmap, MipRole::Lightmap}};
        found = lightmapped_.emplace(std::move(key), std::move(pair)).first;
        ++diffuse->lightmap_refs;
        if (diffuse != lightmap)
            ++lightmap->lightmap_refs;
    }
    request(diffuse->texture, TextureConsumer::Material, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, false);
    request(lightmap->texture, TextureConsumer::Material, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, false);
    R_ASSERT2(found->second.pass == &pass, "Vulkan lightmap belongs to another pass");
    ++found->second.refs;
    result = found->second.set;
    error.clear();
    return true;
}

void GameTextureFactory::release_lightmapped_material(VkDescriptorSet set, DeferredPass &pass)
{
    if (!set)
        return;
    for (auto it = lightmapped_.begin(); it != lightmapped_.end(); ++it)
    {
        auto &pair = it->second;
        if (pair.set != set)
            continue;
        R_ASSERT2(pair.pass == &pass && pair.refs, "unknown Vulkan lightmap lease");
        if (--pair.refs)
            return;
        R_ASSERT2(retirement_idle(), "Vulkan lightmap retirement requires idle GPU frames");
        mip_bindings_.erase(pair.set);
        pass.release_gbuffer(pair.set);
        --pair.diffuse->lightmap_refs;
        if (pair.diffuse != pair.lightmap)
            --pair.lightmap->lightmap_refs;
        const std::string diffuse_path = pair.diffuse_path, lightmap_path = pair.lightmap_path;
        lightmapped_.erase(it);
        evict_if_unused(diffuse_path);
        if (lightmap_path != diffuse_path)
            evict_if_unused(lightmap_path);
        return;
    }
    R_ASSERT2(false, "unknown Vulkan lightmap descriptor");
}

bool GameTextureFactory::terrain_material(const std::string &diffuse_name, const std::string &lightmap_name,
                                          const TerrainMaterialTextures &channels, DeferredPass &pass,
                                          VkDescriptorSet &result, std::string &error)
{
    result = VK_NULL_HANDLE;
    if (!channels.enabled)
    {
        error = "terrain channels are missing";
        return false;
    }
    TerrainMaterial item;
    const std::string diffuse = trim_texture_name(diffuse_name);
    const std::array<std::string, 7> names{diffuse,
                                           trim_texture_name(lightmap_name),
                                           diffuse + "_mask",
                                           channels.detail[0],
                                           channels.detail[1],
                                           channels.detail[2],
                                           channels.detail[3]};
    std::string key;
    for (size_t i = 0; i < names.size(); ++i)
    {
        if (!load(names[i], item.assets[i], error))
            return false;
        if (item.assets[i]->volume || item.assets[i]->cube || item.assets[i]->layers != 1)
        {
            constexpr const char *roles[]{"base", "lightmap", "mask", "R2-R", "R2-G", "R2-B", "R2-A"};
            error = "terrain texture slot " + std::to_string(i) + " (" + roles[i] + ") requires 2D DDS: " + names[i];
            return false;
        }
        item.paths[i] = item.assets[i]->cache_key;
        key += item.paths[i];
        key.push_back('\0');
    }
    auto found = terrain_.find(key);
    if (found == terrain_.end())
    {
        std::array<VkImageView, SurfaceMaterialBaseTextureCount> views{};
        for (size_t i = 0; i < views.size(); ++i)
            views[i] = item.assets[i]->texture.view;
        if (!pass.terrain_material(views, sampler_, item.set, error, lightmap_sampler_))
            return false;
        item.pass = &pass;
        for (size_t i = 0; i < item.count; ++i)
            if (std::find(item.assets.begin(), item.assets.begin() + i, item.assets[i]) == item.assets.begin() + i)
                ++item.assets[i]->lightmap_refs;
        track_material(item);
        found = terrain_.emplace(std::move(key), std::move(item)).first;
    }
    R_ASSERT2(found->second.pass == &pass, "Vulkan terrain belongs to another pass");
    for (size_t i = 0; i < found->second.count; ++i)
        if (const auto* asset = found->second.assets[i])
            request(asset->texture, TextureConsumer::Material, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, false);
    ++found->second.refs;
    result = found->second.set;
    error.clear();
    return true;
}

bool GameTextureFactory::detail_material(const std::string &diffuse_name, const std::string &lightmap_name,
                                         const std::string &detail_name, DeferredPass &pass, VkDescriptorSet &result,
                                         std::string &error)
{
    result = VK_NULL_HANDLE;
    TerrainMaterial item;
    const std::array<std::string, 7> names{trim_texture_name(diffuse_name), trim_texture_name(lightmap_name),
                                           trim_texture_name(detail_name),  trim_texture_name(detail_name),
                                           trim_texture_name(detail_name),  trim_texture_name(detail_name),
                                           trim_texture_name(detail_name)};
    std::string key = "single-detail";
    key.push_back('\0');
    for (size_t i = 0; i < names.size(); ++i)
    {
        if (!load(names[i], item.assets[i], error))
            return false;
        if (item.assets[i]->volume || item.assets[i]->cube || item.assets[i]->layers != 1)
        {
            error = "single detail texture slot " + std::to_string(i) +
                    (i == 0   ? " (base)"
                     : i == 1 ? " (lightmap)"
                              : " (detail)") +
                    " requires 2D DDS: " + names[i];
            return false;
        }
        item.paths[i] = item.assets[i]->cache_key;
        key += item.paths[i];
        key.push_back('\0');
    }
    auto found = terrain_.find(key);
    if (found == terrain_.end())
    {
        std::array<VkImageView, SurfaceMaterialBaseTextureCount> views{};
        for (size_t i = 0; i < views.size(); ++i)
            views[i] = item.assets[i]->texture.view;
        if (!pass.terrain_material(views, sampler_, item.set, error, lightmap_sampler_))
            return false;
        item.pass = &pass;
        for (size_t i = 0; i < item.count; ++i)
            if (std::find(item.assets.begin(), item.assets.begin() + i, item.assets[i]) == item.assets.begin() + i)
                ++item.assets[i]->lightmap_refs;
        track_material(item);
        found = terrain_.emplace(std::move(key), std::move(item)).first;
    }
    R_ASSERT2(found->second.pass == &pass, "Vulkan detail belongs to another pass");
    for (size_t i = 0; i < found->second.count; ++i)
        if (const auto* asset = found->second.assets[i])
            request(asset->texture, TextureConsumer::Material, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, false);
    ++found->second.refs;
    result = found->second.set;
    error.clear();
    return true;
}

bool GameTextureFactory::environment_material(const std::string &diffuse_name, const std::string &lightmap_name,
                                              const std::string &environment_name, bool cube, DeferredPass &pass,
                                              VkDescriptorSet &result, std::string &error)
{
    result = VK_NULL_HANDLE;
    TerrainMaterial item;
    const std::string diffuse = trim_texture_name(diffuse_name);
    const std::string lightmap = lightmap_name.empty() ? diffuse : trim_texture_name(lightmap_name);
    const std::string environment = trim_texture_name(environment_name);
    const std::array<std::string, 7> names{diffuse, lightmap, environment, diffuse, diffuse, diffuse, diffuse};
    std::string key = "environment";
    key.push_back('\0');
    for (size_t i = 0; i < names.size(); ++i)
    {
        if (!load(names[i], item.assets[i], error))
            return false;
        if (i < 2 && (item.assets[i]->volume || item.assets[i]->cube || item.assets[i]->layers != 1))
        {
            error = "environment texture slot " + std::to_string(i) + " requires 2D DDS: " + names[i];
            return false;
        }
        item.paths[i] = item.assets[i]->cache_key;
        key += item.paths[i];
        key.push_back('\0');
    }
    const bool valid_environment_shape = cube ?
        !item.assets[2]->volume && item.assets[2]->cube &&
            item.assets[2]->layers >= 6u && item.assets[2]->layers % 6u == 0 :
        !item.assets[2]->volume && !item.assets[2]->cube && item.assets[2]->layers == 1u;
    if (!valid_environment_shape)
    {
        error = "environment texture '" + environment_name + (cube ? "' must be a cubemap DDS" : "' must be a 2D DDS");
        return false;
    }
    auto found = terrain_.find(key);
    if (found == terrain_.end())
    {
        std::array<VkImageView, SurfaceMaterialBaseTextureCount> views{};
        for (size_t i = 0; i < views.size(); ++i)
            views[i] = item.assets[i]->texture.view;
        if (!pass.terrain_material(views, sampler_, item.set, error, lightmap_sampler_))
            return false;
        std::array<ShaderImageShape, SurfaceMaterialTextureCount> image_shapes{};
        image_shapes.fill({ShaderImageDimension::TwoD, false, false});
        if (cube)
            image_shapes[2] = {ShaderImageDimension::Cube, item.assets[2]->layers > 6u, false};
        pass.set_material_image_shapes(item.set, image_shapes);
        item.pass = &pass;
        for (size_t i = 0; i < item.count; ++i)
            if (std::find(item.assets.begin(), item.assets.begin() + i, item.assets[i]) == item.assets.begin() + i)
                ++item.assets[i]->lightmap_refs;
        track_material(item);
        found = terrain_.emplace(std::move(key), std::move(item)).first;
    }
    R_ASSERT2(found->second.pass == &pass, "Vulkan environment material belongs to another pass");
    for (size_t i = 0; i < found->second.count; ++i)
        if (const auto* asset = found->second.assets[i])
            request(asset->texture, TextureConsumer::Material, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, false);
    ++found->second.refs;
    result = found->second.set;
    error.clear();
    return true;
}

void GameTextureFactory::release_terrain_material(VkDescriptorSet set, DeferredPass &pass)
{
    if (!set)
        return;
    for (auto it = terrain_.begin(); it != terrain_.end(); ++it)
    {
        auto &item = it->second;
        if (item.set != set)
            continue;
        R_ASSERT2(item.pass == &pass && item.refs, "unknown Vulkan terrain lease");
        if (--item.refs)
            return;
        R_ASSERT2(retirement_idle(), "Vulkan terrain retirement requires idle GPU frames");
        mip_bindings_.erase(set);
        pass.release_gbuffer(set);
        for (size_t i = 0; i < item.count; ++i)
            if (std::find(item.assets.begin(), item.assets.begin() + i, item.assets[i]) == item.assets.begin() + i)
                --item.assets[i]->lightmap_refs;
        const auto paths = item.paths;
        terrain_.erase(it);
        for (const auto &path : paths)
            if (!path.empty())
                evict_if_unused(path);
        return;
    }
    R_ASSERT2(false, "unknown Vulkan terrain descriptor");
}

bool GameTextureFactory::surface_material(
    const std::array<std::string, SurfaceMaterialTextureCount> &names, const SurfaceParameters &parameters,
                                          DeferredPass &pass, VkDescriptorSet &result, std::string &error,
                                          bool cube_environment, bool clamp)
{
    result = VK_NULL_HANDLE;
    TerrainMaterial item;
    item.count = names.size();
    item.clamp = clamp;
    std::array<ShaderImageShape, SurfaceMaterialTextureCount> image_shapes{};
    image_shapes.fill({ShaderImageDimension::TwoD, false, false});
    std::string key = "surface";
    key.push_back('\0');
    key.push_back(clamp ? '\1' : '\0');
    key.push_back(cube_environment ? '\1' : '\0');
    std::array<std::pair<std::string, bool>, SurfaceMaterialTextureCount> requests;
    for (size_t i = 0; i < names.size(); ++i)
    {
        const bool linear_data = surface_linear_slot(i, parameters);
        auto& request = requests[i];
        request = {trim_texture_name(names[i].empty() ? names[0] : names[i]), linear_data};
        const std::string& name = request.first;
        const auto previous = std::find(requests.begin(), requests.begin() + i, request);
        if (previous != requests.begin() + i)
        {
            const auto slot = previous - requests.begin();
            item.assets[i] = item.assets[slot];
            item.paths[i] = item.paths[slot];
        }
        else
        {
            if (!load(name, item.assets[i], error, false, linear_data))
            {
                error = "surface slot " + std::to_string(i) + " ('" + name + "'): " + error;
                return false;
            }
            item.paths[i] = item.assets[i]->cache_key;
        }
        const bool expects_cube = i == 2 && cube_environment;
        const bool valid_shape = expects_cube ?
            !item.assets[i]->volume && item.assets[i]->cube &&
                item.assets[i]->layers >= 6u && item.assets[i]->layers % 6u == 0 :
            !item.assets[i]->cube;
        if (!valid_shape)
        {
            error = "surface slot " + std::to_string(i) +
                    (expects_cube ? " requires cube DDS: " : " requires a 2D or 2D-array DDS: ") + name;
            return false;
        }
        if (expects_cube)
            image_shapes[i] = {ShaderImageDimension::Cube, item.assets[i]->layers > 6u, false};
        else if (item.assets[i]->volume)
            image_shapes[i] = {ShaderImageDimension::ThreeD, false, false};
        else if (item.assets[i]->layers > 1)
            image_shapes[i] = {ShaderImageDimension::TwoD, true, false};
        key += item.paths[i];
        key.push_back('\0');
    }
    // Surface data belongs to a descriptor and may differ for the same DDS.
    key.append(reinterpret_cast<const char *>(&parameters), sizeof(parameters));
    auto found = terrain_.find(key);
    if (found == terrain_.end())
    {
        std::array<VkImageView, SurfaceMaterialTextureCount> views;
        for (size_t i = 0; i < views.size(); ++i)
            views[i] = item.assets[i]->texture.view;
        const VkSampler material_sampler = clamp ? ui_sampler_ : sampler_;
        if (!pass.surface_material(views, material_sampler, item.set, error, lightmap_sampler_))
            return false;
        pass.set_material_image_shapes(item.set, image_shapes);
        pass.set_surface_parameters(item.set, parameters);
        item.pass = &pass;
        for (size_t i = 0; i < item.count; ++i)
            if (std::find(item.assets.begin(), item.assets.begin() + i, item.assets[i]) == item.assets.begin() + i)
                ++item.assets[i]->lightmap_refs;
        track_material(item);
        found = terrain_.emplace(std::move(key), std::move(item)).first;
    }
    R_ASSERT2(found->second.pass == &pass, "Vulkan surface belongs to another pass");
    for (size_t i = 0; i < found->second.count; ++i)
        if (const auto* asset = found->second.assets[i])
            request(asset->texture, TextureConsumer::Material, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, false);
    ++found->second.refs;
    result = found->second.set;
    error.clear();
    return true;
}

float GameTextureFactory::terrain_detail_scale(const std::string &diffuse) const
{
    // Same THM_CHUNK_DETAIL_EXT as STextureParams::Load. FS resolves archived
    // game data and loose mod overrides without requiring an extracted game.
    string_path path;
    const std::string name = trim_texture_name(diffuse);
    const bool found =
        FS.exist(path, "$level$", name.c_str(), ".thm") || FS.exist(path, "$game_textures$", name.c_str(), ".thm");
    if (!found)
        return 1.f;
    IReader *reader = FS.r_open(path);
    if (!reader)
        return 1.f;
    float scale = 1.f;
    const size_t chunk_size =
        std::min(reader->find_chunk(0x0815), static_cast<size_t>(std::max<intptr_t>(0, reader->elapsed())));
    if (chunk_size)
    {
        const auto *bytes = static_cast<const char *>(reader->pointer());
        const auto *end = std::memchr(bytes, 0, chunk_size);
        if (end && static_cast<size_t>(static_cast<const char *>(end) - bytes) + 1 + sizeof(float) <= chunk_size)
        {
            float value;
            std::memcpy(&value, static_cast<const char *>(end) + 1, sizeof(value));
            if (std::isfinite(value) && value > 0.f)
                scale = value;
        }
    }
    FS.r_close(reader);
    return scale;
}

bool GameTextureFactory::height_field(const std::string &bump_aux, const HeightField *&result, std::string &error)
{
    result = nullptr;
    string_path path;
    if (!FS.exist(path, "$level$", bump_aux.c_str(), ".dds") &&
        !FS.exist(path, "$game_textures$", bump_aux.c_str(), ".dds"))
    {
        error = "HM auxiliary DDS not found: " + bump_aux;
        return false;
    }
    const auto cached = height_fields_.find(path);
    if (cached != height_fields_.end())
    {
        result = &cached->second;
        error.clear();
        return true;
    }
    IReader *reader = FS.r_open(path);
    if (!reader)
    {
        error = "HM auxiliary DDS cannot be opened: " + bump_aux;
        return false;
    }
    DdsTexture decoded;
    const bool valid = decode_dds(reader->pointer(), reader->length(), false, decoded, error);
    FS.r_close(reader);
    if (!valid)
    {
        error = "HM auxiliary DDS '" + bump_aux + "': " + error;
        return false;
    }
    if (decoded.volume || decoded.cube || decoded.extent.width > 4096 || decoded.extent.height > 4096 ||
        decoded.extent.depth != 1 || decoded.copies.empty() ||
        (decoded.format != VK_FORMAT_R8G8B8A8_UNORM && decoded.format != VK_FORMAT_R8G8B8A8_SRGB &&
         decoded.format != VK_FORMAT_B8G8R8A8_UNORM && decoded.format != VK_FORMAT_B8G8R8A8_SRGB))
    {
        error = "HM auxiliary DDS requires a 2D RGBA height channel";
        return false;
    }
    const size_t pixels = size_t(decoded.extent.width) * decoded.extent.height;
    const size_t offset = size_t(decoded.copies.front().bufferOffset);
    if (pixels > (decoded.pixels.size() - std::min(decoded.pixels.size(), offset)) / 4)
    {
        error = "HM auxiliary DDS base mip is truncated";
        return false;
    }
    HeightField field;
    field.width = decoded.extent.width;
    field.height = decoded.extent.height;
    field.values.resize(pixels);
    const size_t blue = decoded.format == VK_FORMAT_B8G8R8A8_UNORM || decoded.format == VK_FORMAT_B8G8R8A8_SRGB ? 0 : 2;
    for (size_t i = 0; i < pixels; ++i)
        field.values[i] = decoded.pixels[offset + i * 4 + blue];
    result = &height_fields_.emplace(path, std::move(field)).first->second;
    error.clear();
    return true;
}

bool GameTextureFactory::texture_detail_metadata(const std::string &diffuse, DetailMetadata &detail,
                                                 std::string &error) const
{
    detail = {};
    const std::string name = trim_texture_name(diffuse);
    const auto find_implicit_maps = [&] {
        if (name.empty()) return;
        std::string base = name;
        if (base.size() > 2 && base.compare(base.size() - 2, 2, "_d") == 0)
            base.resize(base.size() - 2);
        const auto find = [&](std::string& texture, const char* suffix) {
            if (!texture.empty()) return;
            const auto candidate = base + suffix;
            string_path map_path;
            if (FS.exist(map_path, "$level$", candidate.c_str(), ".dds") ||
                FS.exist(map_path, "$game_textures$", candidate.c_str(), ".dds"))
                texture = candidate;
        };
        find(detail.pbr_texture, "_pbr");
        find(detail.parallax_texture, "_parallax");
    };
    string_path path;
    if (!FS.exist(path, "$level$", name.c_str(), ".thm") && !FS.exist(path, "$game_textures$", name.c_str(), ".thm"))
    {
        find_implicit_maps();
        error.clear();
        return true;
    } // Metadata is optional for implicit detail.
    const uint32_t age = FS.get_file_age(path);
    const int bytes = FS.file_length(path);
    if (const auto found = detail_metadata_cache_.find(path); found != detail_metadata_cache_.end() &&
        found->second.age == age && found->second.bytes == bytes)
    {
        detail = found->second.value;
        find_implicit_maps();
        error.clear();
        return true;
    }
    IReader *reader = FS.r_open(path);
    if (!reader)
    {
        error = std::string(path) + " / texture THM cannot be opened";
        return false;
    }
    const size_t parameter_size = reader->find_chunk(0x0812);
    const auto *params =
        parameter_size && reader->elapsed() >= 0 ? static_cast<const uint8_t *>(reader->pointer()) : nullptr;
    const size_t bounded_params = params ? std::min(parameter_size, static_cast<size_t>(reader->elapsed())) : 0;
    const size_t extension_size = reader->find_chunk(0x0815);
    const auto *extension =
        extension_size && reader->elapsed() >= 0 ? static_cast<const uint8_t *>(reader->pointer()) : nullptr;
    const size_t bounded_extension = extension ? std::min(extension_size, static_cast<size_t>(reader->elapsed())) : 0;
    const auto bounded_chunk = [reader](uint32_t id, size_t &length) -> const uint8_t * {
        const size_t size = reader->find_chunk(id);
        if (!size || reader->elapsed() < 0)
        {
            length = 0;
            return nullptr;
        }
        length = std::min(size, static_cast<size_t>(reader->elapsed()));
        return static_cast<const uint8_t *>(reader->pointer());
    };
    MetadataExtras extras;
    extras.bump = bounded_chunk(0x0817, extras.bump_size);
    extras.material = bounded_chunk(0x0816, extras.material_size);
    extras.external_normal = bounded_chunk(0x0818, extras.external_normal_size);
    extras.metallic = bounded_chunk(0x081a, extras.metallic_size);
    extras.roughness = bounded_chunk(0x081b, extras.roughness_size);
    extras.ao = bounded_chunk(0x081c, extras.ao_size);
    extras.parallax = bounded_chunk(0x081d, extras.parallax_size);
    extras.pbr = bounded_chunk(0x081e, extras.pbr_size);
    const bool valid =
        decode_detail_metadata(params, bounded_params, extension, bounded_extension, detail, error, extras);
    FS.r_close(reader);
    if (!valid)
    {
        error = std::string(path) + " / " + error;
        return false;
    }
    detail_metadata_cache_.insert_or_assign(path, CachedMetadata{detail, age, bytes});
    find_implicit_maps();
    error.clear();
    return true;
}

bool GameTextureFactory::decode_detail_metadata(const uint8_t *params, size_t params_size, const uint8_t *extension,
                                                size_t extension_size, DetailMetadata &detail, std::string &error,
                                                const MetadataExtras &extras)
{
    detail = {};
    if (!params || params_size < 8)
    {
        error = "THM_CHUNK_TEXTUREPARAM is missing or truncated";
        return false;
    }
    constexpr uint32_t diffuse_detail = 1u << 23, bump_detail = 1u << 26;
    const uint32_t flags =
        uint32_t(params[4]) | uint32_t(params[5]) << 8 | uint32_t(params[6]) << 16 | uint32_t(params[7]) << 24;
    detail.diffuse = (flags & diffuse_detail) != 0;
    detail.normal = (flags & bump_detail) != 0;
    if (extension && extension_size)
    {
        const auto *bytes = reinterpret_cast<const char *>(extension);
        const auto *end = static_cast<const char *>(std::memchr(bytes, 0, extension_size));
        if (!end || extension_size - (end - bytes) - 1 < sizeof(float))
        {
            error = "THM_CHUNK_DETAIL_EXT is truncated";
            return false;
        }
        detail.texture.assign(bytes, end);
        std::memcpy(&detail.scale, end + 1, sizeof(float));
        if (!std::isfinite(detail.scale) || detail.scale <= 0.f)
        {
            error = "THM_CHUNK_DETAIL_EXT has invalid scale";
            return false;
        }
    }
    // TextureDescrManager creates a detail association only when both the
    // usage bits and a nonempty detail name are present. Stock THMs can keep
    // the bits while leaving the name empty (or omitting this older chunk).
    // Keep decoding the other material channels, but do not request a detail
    // DDS that the original renderer would never bind.
    if (detail.texture.empty())
        detail.diffuse = detail.normal = false;
    const auto bounded_name = [&error](const uint8_t *bytes, size_t length, std::string &out,
                                       const char *chunk) -> bool {
        const auto *end = bytes ? static_cast<const uint8_t *>(std::memchr(bytes, 0, length)) : nullptr;
        if (!end)
        {
            error = std::string(chunk) + " has an unterminated texture name";
            return false;
        }
        out.assign(reinterpret_cast<const char *>(bytes), reinterpret_cast<const char *>(end));
        return true;
    };
    const auto read32 = [](const uint8_t *bytes) -> uint32_t {
        return uint32_t(bytes[0]) | uint32_t(bytes[1]) << 8 | uint32_t(bytes[2]) << 16 | uint32_t(bytes[3]) << 24;
    };
    if (extras.bump)
    {
        if (extras.bump_size < 9)
        {
            error = "THM_CHUNK_BUMP is truncated";
            return false;
        }
        std::memcpy(&detail.bump_height, extras.bump, sizeof(float));
        detail.bump_mode = read32(extras.bump + 4);
        if (!std::isfinite(detail.bump_height) || detail.bump_mode < 1 || detail.bump_mode > 3)
        {
            error = "THM_CHUNK_BUMP has invalid height or mode";
            return false;
        }
        if (!bounded_name(extras.bump + 8, extras.bump_size - 8, detail.bump_texture, "THM_CHUNK_BUMP"))
            return false;
        if (detail.bump_mode >= 2 && detail.bump_texture.empty())
        {
            error = "THM_CHUNK_BUMP mode requires a texture name";
            return false;
        }
    }
    if (extras.material)
    {
        if (extras.material_size < 8)
        {
            error = "THM_CHUNK_MATERIAL is truncated";
            return false;
        }
        detail.material = read32(extras.material);
        std::memcpy(&detail.material_weight, extras.material + 4, sizeof(float));
        if (detail.material > 3 || !std::isfinite(detail.material_weight))
        {
            error = "THM_CHUNK_MATERIAL has invalid material or weight";
            return false;
        }
    }
    if (extras.external_normal && !bounded_name(extras.external_normal, extras.external_normal_size,
                                                detail.external_normal_texture, "THM_CHUNK_EXT_NORMALMAP"))
        return false;
    if ((extras.metallic && !bounded_name(extras.metallic, extras.metallic_size, detail.metallic_texture, "THM_CHUNK_PBR_METALLIC")) ||
        (extras.roughness && !bounded_name(extras.roughness, extras.roughness_size, detail.roughness_texture, "THM_CHUNK_PBR_ROUGHNESS")) ||
        (extras.ao && !bounded_name(extras.ao, extras.ao_size, detail.ao_texture, "THM_CHUNK_PBR_AO")) ||
        (extras.parallax && !bounded_name(extras.parallax, extras.parallax_size, detail.parallax_texture, "THM_CHUNK_PBR_PARALLAX")) ||
        (extras.pbr && !bounded_name(extras.pbr, extras.pbr_size, detail.pbr_texture, "THM_CHUNK_PBR_PACKED")))
        return false;
    error.clear();
    return true;
}

bool GameTextureFactory::ui(const std::string &texture_name, ScenePass &pass, VkDescriptorSet &result,
                            std::string &error, VkExtent2D *extent, bool clamp)
{
    result = VK_NULL_HANDLE;
    Asset *asset;
    if (!load(texture_name, asset, error))
        return false;
    if (asset->volume || asset->cube || asset->layers != 1)
    {
        error = "UI texture requires a 2D DDS: " + texture_name;
        return false;
    }
    VkDescriptorSet &set = clamp ? asset->ui_set : asset->wrap_ui_set;
    if (!set)
    {
        if (!pass.create_ui_texture_set(asset->texture.view, clamp ? ui_sampler_ : sampler_, set, error))
        {
            evict_if_unused(asset->cache_key);
            return false;
        }
        ui_assets_.emplace(set, asset);
    }
    R_ASSERT2(!asset->ui_pass || asset->ui_pass == &pass, "Vulkan UI descriptor belongs to a different pass");
    request(asset->texture, TextureConsumer::UI, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
    asset->demand.pin();
    asset->ui_pass = &pass;
    ++(clamp ? asset->ui_refs : asset->wrap_ui_refs);
    result = set;
    if (extent)
        *extent = asset->extent;
    error.clear();
    return true;
}

bool GameTextureFactory::ui_pixels(const uint8_t *rgba, uint32_t width, uint32_t height, ScenePass &pass,
                                   VkDescriptorSet &result, std::string &error, bool clamp)
{
    result = VK_NULL_HANDLE;
    if (!device_ || !rgba || !width || !height || width > 8192 || height > 8192)
    {
        error = "invalid dynamic UI texture";
        return false;
    }
    DdsTexture pixels;
    pixels.format = VK_FORMAT_R8G8B8A8_UNORM;
    pixels.extent = {width, height, 1};
    pixels.mip_levels = 1;
    pixels.pixels.assign(rgba, rgba + size_t(width) * height * 4);
    VkBufferImageCopy copy{};
    copy.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    copy.imageSubresource.layerCount = 1;
    copy.imageExtent = {width, height, 1};
    pixels.copies.push_back(copy);
    Asset asset;
    if (!upload_texture(device_, queue_, pool_, memory_, dispatch_, pixels, asset.texture, pending_, states_, error))
        return false;
    if (!pass.create_ui_texture_set(asset.texture.view, clamp ? ui_sampler_ : sampler_,
                                    clamp ? asset.ui_set : asset.wrap_ui_set, error))
    {
        R_ASSERT2(wait_for_uploads(device_, pool_, dispatch_, pending_), "dynamic UI upload did not finish");
        states_.forget_image(asset.texture.image);
        destroy_texture(device_, dispatch_, asset.texture);
        return false;
    }
    asset.extent = {width, height};
    asset.bytes = asset.texture.required_bytes;
    asset.demand.pin();
    (clamp ? asset.ui_refs : asset.wrap_ui_refs) = 1;
    request(asset.texture, TextureConsumer::UI, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
    asset.ui_pass = &pass;
    result = clamp ? asset.ui_set : asset.wrap_ui_set;
    asset.cache_key = "#dynamic-ui-" + std::to_string(++transient_id_);
    const std::string asset_name = asset.cache_key;
    const auto [it, inserted] = assets_.emplace(asset_name, std::move(asset));
    R_ASSERT2(inserted, "dynamic Vulkan UI texture key collision");
    ui_assets_.emplace(result, &it->second);
    dynamic_ui_assets_.emplace(result, &it->second);
    error.clear();
    return true;
}

bool GameTextureFactory::update_ui_pixels(VkDescriptorSet set, const uint8_t *rgba,
    uint32_t width, uint32_t height, std::string &error)
{
    if (!set || !rgba || !width || !height)
    {
        error = "invalid persistent dynamic UI texture update";
        return false;
    }
    const auto found = dynamic_ui_assets_.find(set);
    if (found != dynamic_ui_assets_.end())
    {
        const Asset& asset = *found->second;
        if (asset.extent.width != width || asset.extent.height != height || !asset.texture.image)
        {
            error = "persistent dynamic UI texture extent or image does not match its descriptor";
            return false;
        }
        return xray::render::vulkan::update_texture_pixels(device_, queue_, pool_, memory_, dispatch_,
            asset.texture, width, height, rgba, found->second->ui_upload, error);
    }
    error = "persistent dynamic UI texture descriptor is not owned by this factory";
    return false;
}

void GameTextureFactory::evict_if_unused(const std::string &name)
{
    auto it = assets_.find(name);
    if (it == assets_.end() || it->second.material_refs || it->second.clamp_material_refs || it->second.lightmap_refs ||
        it->second.ui_refs || it->second.wrap_ui_refs || it->second.environment_refs)
        return;
    if (mip_wanted_ == &it->second) mip_wanted_ = nullptr;
    if (mip_transfer_.generation == it->second.texture.generation && mip_transfer_.candidate.image)
        discard_mip_transfer();
    const auto retired = retire_texture_copy(device_, pool_, dispatch_, pending_, it->second.texture);
    R_ASSERT2(retired == VK_SUCCESS || retired == VK_ERROR_DEVICE_LOST,
              "Vulkan texture upload did not complete before release");
    destroy_persistent_texture_upload(device_, pool_, dispatch_, it->second.ui_upload);
    if (it->second.ui_set)
    {
        ui_assets_.erase(it->second.ui_set);
        dynamic_ui_assets_.erase(it->second.ui_set);
    }
    if (it->second.wrap_ui_set)
    {
        ui_assets_.erase(it->second.wrap_ui_set);
        dynamic_ui_assets_.erase(it->second.wrap_ui_set);
    }
    states_.forget_image(it->second.texture.image);
    destroy_texture(device_, dispatch_, it->second.texture);
    assets_.erase(it);
}

bool GameTextureFactory::forward_projection(const xr_vector<std::string>& names, VkImageView& view, std::string& error)
{
    std::string key = "$vulkan/forward-projection";
    for (const auto& name : names) key += "|" + name;
    auto found = assets_.find(key);
    if (found == assets_.end())
    {
        xr_vector<DdsTexture> sources;
        sources.reserve(names.size());
        for (const auto& name : names)
        {
            DdsSource source;
            if (!resolve_dds(name, false, false, source, error)) return false;
            auto* reader = FS.r_open(source.path.c_str());
            if (!reader)
            {
                error = "cannot read spot projection " + name;
                return false;
            }
            sources.emplace_back();
            const bool ok = decode_dds(reader->pointer(), reader->length(), false, sources.back(), error,
                source.limit, source.skip);
            FS.r_close(reader);
            if (!ok) return false;
        }
        DdsTexture array;
        if (!make_forward_projection(sources, array))
        {
            error = "invalid spot projection array";
            return false;
        }
        Asset asset;
        if (!upload_texture(device_, queue_, pool_, memory_, dispatch_, array, asset.texture, pending_, states_, error))
            return false;
        asset.extent = {array.extent.width, array.extent.height};
        asset.layers = array.layers;
        found = assets_.emplace(key, std::move(asset)).first;
    }
    ++found->second.environment_refs;
    request(found->second.texture, TextureConsumer::Environment, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
    view = found->second.texture.view;
    return true;
}

bool GameTextureFactory::projection_texture(const std::string &name, VkImageView &view, std::string &error,
                                            bool force_linear)
{
    if (!name.empty())
    {
        Asset *asset = nullptr;
        if (!load(name, asset, error, false, force_linear))
            return false;
        if (asset->volume || asset->cube || asset->layers != 1)
        {
            error = "spot projection needs a 2D texture";
            return false;
        }
        asset->demand.pin();
        ++asset->environment_refs;
        request(asset->texture, TextureConsumer::Compute,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
        view = asset->texture.view;
        return true;
    }
    auto found = assets_.find("$vulkan/white");
    if (found == assets_.end())
    {
        DdsTexture source;
        source.format = VK_FORMAT_R8G8B8A8_UNORM;
        source.extent = {1, 1, 1};
        source.mip_levels = source.layers = 1;
        source.pixels = {255, 255, 255, 255};
        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {1, 1, 1};
        source.copies.push_back(copy);
        Asset asset;
        if (!upload_texture(device_, queue_, pool_, memory_, dispatch_, source, asset.texture, pending_, states_,
                            error))
            return false;
        asset.extent = {1, 1};
        found = assets_.emplace("$vulkan/white", std::move(asset)).first;
    }
    ++found->second.environment_refs;
    request(found->second.texture, TextureConsumer::Environment,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
    view = found->second.texture.view;
    error.clear();
    return true;
}

bool GameTextureFactory::neutral_environment(VkImageView& view, std::string& error)
{
    auto found = assets_.find("$vulkan/neutral-environment");
    if (found == assets_.end())
    {
        DdsTexture source;
        source.format = VK_FORMAT_R8G8B8A8_UNORM;
        source.extent = {1, 1, 1};
        source.mip_levels = 1;
        source.layers = 6;
        source.cube = true;
        source.pixels.resize(4 * source.layers);
        for (uint32_t face = 0; face < source.layers; ++face)
        {
            VkBufferImageCopy copy{};
            copy.bufferOffset = 4 * face;
            copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, face, 1};
            copy.imageExtent = source.extent;
            source.copies.push_back(copy);
        }
        Asset asset;
        if (!upload_texture(device_, queue_, pool_, memory_, dispatch_, source, asset.texture, pending_, states_, error))
            return false;
        asset.extent = {1, 1};
        asset.layers = 6;
        asset.cube = true;
        asset.environment_refs = 1;
        found = assets_.emplace("$vulkan/neutral-environment", std::move(asset)).first;
    }
    request(found->second.texture, TextureConsumer::Environment,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
    view = found->second.texture.view;
    return true;
}

bool GameTextureFactory::environment(const std::string &name, VkImageView &view, std::string &error)
{
    view = VK_NULL_HANDLE;
    Asset *asset = nullptr;
    if (!load(name, asset, error))
        return false;
    if (asset->volume || (asset->cube && asset->layers != 6) || (!asset->cube && asset->layers != 1))
    {
        error = "weather and environment descriptors require a 2D texture or single cubemap DDS: " + name;
        return false;
    }
    asset->demand.pin();
    ++asset->environment_refs;
    request(asset->texture, TextureConsumer::Environment,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
    view = asset->texture.view;
    return true;
}

bool GameTextureFactory::image_shape(VkImageView view, ShaderImageShape& shape) const
{
    shape = {};
    if (!view)
        return false;
    for (const auto& [name, asset] : assets_)
    {
        if (asset.texture.view != view)
            continue;
        shape.dimension = asset.volume ? ShaderImageDimension::ThreeD :
            asset.cube ? ShaderImageDimension::Cube : ShaderImageDimension::TwoD;
        shape.arrayed = asset.cube ? asset.layers > 6u : !asset.volume && asset.layers > 1u;
        shape.multisampled = false;
        return true;
    }
    return false;
}

VkResult GameTextureFactory::prepare_weather(const std::array<VkImageView, 6>& views,
    std::array<ShaderImageShape, 6>& shapes, std::string& error)
{
    retire_completed_uploads();
    if (dispatch_.device_lost)
    {
        error = "device lost while preparing weather textures";
        return VK_ERROR_DEVICE_LOST;
    }
    std::array<Asset*, 6> bindings{};
    for (size_t i = 0; i < views.size(); ++i)
    {
        const bool cube = i != 2 && i != 3;
        for (auto& entry : assets_)
        {
            auto& asset = entry.second;
            if (!views[i] || asset.texture.view != views[i] || !asset.environment_refs)
                continue;
            if (asset.volume || asset.cube != cube || asset.layers != (cube ? 6u : 1u))
                break;
            if (!texture_ready_for_publication(asset.texture, pending_))
                return VK_NOT_READY;
            bindings[i] = &asset;
            shapes[i] = {};
            shapes[i].dimension = cube ? ShaderImageDimension::Cube : ShaderImageDimension::TwoD;
            break;
        }
        if (!bindings[i])
        {
            error = "missing or incompatible weather texture at binding " + std::to_string(i);
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
    }
    // Acquire the whole set together, including duplicate bindings.
    for (auto* asset : bindings)
        ++asset->environment_refs;
    return VK_SUCCESS;
}

void GameTextureFactory::release_environment(VkImageView view)
{
    if (!view)
        return;
    for (auto &[name, asset] : assets_)
    {
        if (asset.texture.view != view)
            continue;
        R_ASSERT2(asset.environment_refs, "Vulkan environment texture is not leased");
        if (--asset.environment_refs)
            return;
        R_ASSERT2(retirement_idle(), "Vulkan device did not become idle before environment texture release");
        evict_if_unused(name);
        return;
    }
    R_ASSERT2(false, "unknown Vulkan environment texture");
}

void GameTextureFactory::release_material(VkDescriptorSet set, DeferredPass &pass)
{
    if (!set)
        return;
    for (auto &[name, asset] : assets_)
    {
        const bool clamp = asset.clamp_material_set == set;
        if (asset.material_set != set && !clamp)
            continue;
        size_t &refs = clamp ? asset.clamp_material_refs : asset.material_refs;
        R_ASSERT2(refs && asset.material_pass == &pass, "Vulkan material descriptor is not leased by this pass");
        if (--refs)
            return;
        R_ASSERT2(retirement_idle(), "Vulkan device did not become idle before material release");
        mip_bindings_.erase(set);
        pass.release_gbuffer(set);
        if (clamp)
            asset.clamp_material_set = VK_NULL_HANDLE;
        else
            asset.material_set = VK_NULL_HANDLE;
        if (!asset.material_set && !asset.clamp_material_set)
            asset.material_pass = nullptr;
        evict_if_unused(name);
        return;
    }
    R_ASSERT2(false, "unknown Vulkan material descriptor");
}

GameTextureFactory::Asset *GameTextureFactory::find_ui_asset(VkDescriptorSet set)
{
    const auto found = ui_assets_.find(set);
    return found == ui_assets_.end() ? nullptr : found->second;
}

bool GameTextureFactory::retain_ui(VkDescriptorSet set, ScenePass &pass)
{
    if (!set)
        return false;
    Asset *asset = find_ui_asset(set);
    if (!asset || asset->ui_pass != &pass)
        return false;
    size_t &refs = asset->ui_set == set ? asset->ui_refs : asset->wrap_ui_refs;
    if (!refs)
        return false;
    ++refs;
    return true;
}

void GameTextureFactory::release_ui(VkDescriptorSet set, ScenePass &pass)
{
    if (!set)
        return;
    Asset *asset = find_ui_asset(set);
    R_ASSERT2(asset, "unknown Vulkan UI descriptor");
    if (!asset)
        return;
    const bool clamp = asset->ui_set == set;
    size_t &refs = clamp ? asset->ui_refs : asset->wrap_ui_refs;
    R_ASSERT2(refs && asset->ui_pass == &pass, "Vulkan UI descriptor is not leased by this pass");
    if (--refs)
        return;
    R_ASSERT2(retirement_idle(), "Vulkan device did not become idle before UI texture release");
    VkDescriptorSet &released = clamp ? asset->ui_set : asset->wrap_ui_set;
    ui_assets_.erase(released);
    dynamic_ui_assets_.erase(released);
    pass.release_ui_texture_set(released);
    released = VK_NULL_HANDLE;
    if (!asset->ui_set && !asset->wrap_ui_set)
        asset->ui_pass = nullptr;
    evict_if_unused(asset->cache_key);
}

void GameTextureFactory::destroy()
{
    end_level_requests();
    mip_wanted_ = nullptr;
    mip_decoder_.reset();
    discard_mip_transfer();
    if (device_)
    {
        R_ASSERT2(retirement_idle(), "Vulkan device did not become idle before texture factory shutdown");
        wait_for_uploads(device_, pool_, dispatch_, pending_);
        destroy_texture_staging_cache(device_, dispatch_, staging_cache_);
        for (auto &[name, pair] : lightmapped_)
            if (pair.set && pair.pass)
                pair.pass->release_gbuffer(pair.set);
        for (auto &[name, item] : terrain_)
            if (item.set && item.pass)
                item.pass->release_gbuffer(item.set);
        for (auto &[name, asset] : assets_)
        {
            if (asset.material_set && asset.material_pass)
                asset.material_pass->release_gbuffer(asset.material_set);
            if (asset.clamp_material_set && asset.material_pass)
                asset.material_pass->release_gbuffer(asset.clamp_material_set);
            if (asset.ui_set && asset.ui_pass)
                asset.ui_pass->release_ui_texture_set(asset.ui_set);
            if (asset.wrap_ui_set && asset.ui_pass)
                asset.ui_pass->release_ui_texture_set(asset.wrap_ui_set);
            destroy_persistent_texture_upload(device_, pool_, dispatch_, asset.ui_upload);
            states_.forget_image(asset.texture.image);
            destroy_texture(device_, dispatch_, asset.texture);
        }
        if (sampler_ && destroy_sampler_)
            destroy_sampler_(device_, sampler_, nullptr);
        if (ui_sampler_ && destroy_sampler_)
            destroy_sampler_(device_, ui_sampler_, nullptr);
        if (lightmap_sampler_ && destroy_sampler_)
            destroy_sampler_(device_, lightmap_sampler_, nullptr);
    }
    ui_assets_.clear();
    dynamic_ui_assets_.clear();
    mip_bindings_.clear();
    assets_.clear();
    detail_metadata_cache_.clear();
    lightmapped_.clear();
    terrain_.clear();
    height_fields_.clear();
    transient_id_ = 0;
    pending_.clear();
    states_ = {};
    device_ = VK_NULL_HANDLE;
    queue_ = VK_NULL_HANDLE;
    pool_ = VK_NULL_HANDLE;
    sampler_ = VK_NULL_HANDLE;
    ui_sampler_ = VK_NULL_HANDLE;
    lightmap_sampler_ = VK_NULL_HANDLE;
    create_sampler_ = nullptr;
    destroy_sampler_ = nullptr;
    wait_idle_ = nullptr;
    sampler_anisotropy_supported_ = false;
    max_sampler_anisotropy_ = 1.f;
    max_sampler_lod_bias_ = 0.f;
    active_anisotropy_ = 1.f;
    active_mip_bias_ = 0.f;
    active_texture_lod_ = 0;
    active_quality_preset_ = 0;
    dispatch_ = {};
}

bool GameTextureFactory::finish_uploads()
{
    return !device_ || wait_for_uploads(device_, pool_, dispatch_, pending_);
}

void GameTextureFactory::retire_completed_uploads()
{
    if (device_)
        collect_completed_uploads(device_, pool_, dispatch_, pending_);
}

void GameTextureFactory::retire_unused()
{
    if (!device_)
        return;
    R_ASSERT2(retirement_idle(), "Vulkan texture retirement requires idle frames");
    for (auto it = assets_.begin(); it != assets_.end();)
    {
        if (it->second.material_refs || it->second.clamp_material_refs || it->second.lightmap_refs ||
            it->second.ui_refs || it->second.wrap_ui_refs || it->second.environment_refs)
        {
            ++it;
            continue;
        }
        auto name = it->first;
        ++it;
        evict_if_unused(name);
    }
}

void GameTextureFactory::invalidate_unused()
{
    // Active descriptors retain their image views until consumers release them.
    // Newly requested assets resolve their VFS path again after retirement.
    retire_unused();
}

bool GameTextureFactory::texture_quality_changed() const
{
    return active_texture_lod_ != psTextureLOD || active_quality_preset_ != quality_preset;
}

bool GameTextureFactory::reload_assets(std::string &error, const std::function<void()> &before_rebind,
                                       const std::function<void()> &after_rebind, bool refresh_texture_quality)
{
    end_level_requests();
    if (!device_)
    {
        error = "Vulkan asset reload needs a device";
        return false;
    }
    if (wait_idle_(device_) != VK_SUCCESS || !finish_uploads())
    {
        error = "Vulkan asset reload needs idle frames and completed uploads";
        return false;
    }
    mip_wanted_ = nullptr;
    mip_decoder_.reset();
    discard_mip_transfer();
    struct Staged
    {
        Asset *asset{};
        UploadedTexture texture;
        VkExtent3D extent{};
        uint32_t layers{1};
        bool cube{};
        bool volume{};
        uint32_t maximum_dimension{};
        unsigned mip_skip{};
    };
    xr_vector<Staged> staged;
    auto discard = [&] {
        if (!finish_uploads())
            R_ASSERT2(wait_idle_(device_) == VK_SUCCESS, "Vulkan reload staging needs an idle device");
        for (auto &item : staged)
        {
            states_.forget_image(item.texture.image);
            destroy_texture(device_, dispatch_, item.texture);
        }
    };
    for (auto &[path, asset] : assets_)
    {
        // Generated resources such as the white projection texture have no DDS source.
        if (asset.source_path.empty())
            continue;
        uint32_t maximum_dimension = asset.maximum_dimension;
        unsigned mip_skip = asset.mip_skip;
        if (refresh_texture_quality)
        {
            resolve_texture_quality(asset.quality_name, asset.quality_managed, maximum_dimension, mip_skip);
            if (maximum_dimension == asset.maximum_dimension && mip_skip == asset.mip_skip)
                continue;
        }
        IReader *source = FS.r_open(asset.source_path.c_str());
        if (!source)
        {
            error = "cannot reopen texture during asset reload: " + path;
            discard();
            return false;
        }
        UploadedTexture replacement;
        VkExtent3D extent{};
        uint32_t layers = 1;
        bool cube = false;
        bool volume = false;
        const bool loaded = upload_engine_texture(device_, queue_, pool_, memory_, dispatch_, source->pointer(),
                                                  source->length(), bc_supported_, replacement, pending_, states_,
                                                  error, &extent, &cube, maximum_dimension, mip_skip,
                                                  asset.force_linear, &layers, &volume);
        FS.r_close(source);
        if (!loaded)
        {
            error = "texture reload " + path + ": " + error;
            discard();
            return false;
        }
        staged.push_back({&asset, replacement, extent, layers, cube, volume, maximum_dimension, mip_skip});
    }
    // Validate the entire replacement batch before touching any live descriptor.
    if (!finish_uploads() || !std::all_of(staged.begin(), staged.end(), [&](const Staged& item) {
            return texture_ready_for_publication(item.texture, pending_, item.asset->texture.generation);
        }))
    {
        error = "texture reload has incomplete or stale uploads";
        discard();
        return false;
    }
    // Keep environment entries alive while their old view leases are dropped.
    // The callback clears the weather descriptor before any old view is freed.
    xr_vector<Asset *> environment_assets;
    if (before_rebind)
    {
        for (auto &[path, asset] : assets_)
            if (asset.environment_refs)
            {
                ++asset.environment_refs;
                environment_assets.push_back(&asset);
            }
        before_rebind();
    }
    for (auto &item : staged)
    {
        Asset &asset = *item.asset;
        if (asset.material_set && asset.material_pass)
            asset.material_pass->update_material(asset.material_set, item.texture.view, sampler_);
        if (asset.clamp_material_set && asset.material_pass)
            asset.material_pass->update_material(asset.clamp_material_set, item.texture.view, ui_sampler_);
        if (asset.ui_set && asset.ui_pass)
            asset.ui_pass->update_ui_texture_set(asset.ui_set, item.texture.view, ui_sampler_);
        if (asset.wrap_ui_set && asset.ui_pass)
            asset.ui_pass->update_ui_texture_set(asset.wrap_ui_set, item.texture.view, sampler_);
        // Old views may still be referenced by multi-texture and bindless sets.
        // Transfer their ownership to the staged batch until all rebinds finish.
        std::swap(asset.texture, item.texture);
        asset.demand.reset(asset.texture.mips.resident);
        asset.failed_mip = UINT32_MAX;
        asset.extent = {item.extent.width, item.extent.height};
        asset.layers = item.layers;
        asset.cube = item.cube;
        asset.volume = item.volume;
        asset.bytes = asset.texture.required_bytes;
        asset.maximum_dimension = item.maximum_dimension;
        asset.mip_skip = item.mip_skip;
    }
    rebind_surface_materials();
    if (after_rebind)
        after_rebind();
    for (auto& item : staged)
    {
        states_.forget_image(item.texture.image);
        destroy_texture(device_, dispatch_, item.texture);
    }
    for (auto *asset : environment_assets)
    {
        R_ASSERT2(asset->environment_refs, "Vulkan weather reload lost its staging lease");
        --asset->environment_refs;
    }
    if (refresh_texture_quality)
    {
        active_texture_lod_ = psTextureLOD;
        active_quality_preset_ = quality_preset;
    }
    ++asset_generation_;
    retire_unused();
    error.clear();
    return true;
}

uint64_t GameTextureFactory::resident_bytes() const
{
    uint64_t bytes = 0;
    for (const auto &[name, asset] : assets_)
        bytes += asset.bytes;
    return bytes;
}
} // namespace xray::render::vulkan
