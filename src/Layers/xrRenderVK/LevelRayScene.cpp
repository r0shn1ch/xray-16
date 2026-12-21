#include "LevelRayScene.h"
#include "xrCommon/xr_string.h"
#include "CommandBarriers.h"
#include "RayBuildSubmission.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_smart_pointers.h"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace xray::render::vulkan
{
namespace
{
bool valid_transform(const VkTransformMatrixKHR& transform)
{
    const auto& m = transform.matrix;
    for (const auto& row : m)
        for (float value : row)
            if (!std::isfinite(value))
                return false;
    const float determinant =
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    return std::isfinite(determinant) && std::abs(determinant) >= 1e-12f;
}

void copy_transform(RayHitBatchInfo& batch, const VkTransformMatrixKHR& transform)
{
    std::memcpy(batch.row0, transform.matrix[0], sizeof(batch.row0));
    std::memcpy(batch.row1, transform.matrix[1], sizeof(batch.row1));
    std::memcpy(batch.row2, transform.matrix[2], sizeof(batch.row2));
}
} // namespace

bool LevelRayScene::build(VkDevice device, VkQueue queue, VkCommandPool pool, const VkPhysicalDeviceMemoryProperties& memory, const BufferUploadDispatch& upload,
    xr_vector<PendingBufferUpload>& pending, const xr_vector<RayGeometryBatch>& batches, const AccelerationStructureDispatch& vk,
    const VkPhysicalDeviceAccelerationStructurePropertiesKHR& properties, xr_string& error, bool allow_transform_updates)
{
    destroy();
    size_t batch_count = 0;
    for (const auto& batch : batches)
        batch_count += !batch.geometries.empty();
    if (!batch_count)
    {
        error.clear();
        return true;
    }
    if (!device ||
        !queue ||
        !pool ||
        !vk.create ||
        !vk.destroy ||
        !vk.get_build_sizes ||
        !vk.cmd_build ||
        !vk.get_address ||
        !vk.get_buffer_address ||
        !upload.allocate_command_buffers ||
        !upload.free_command_buffers ||
        !upload.begin_command_buffer ||
        !upload.end_command_buffer ||
        !upload.cmd_pipeline_barrier ||
        !upload.queue_submit ||
        !upload.create_fence ||
        !upload.destroy_fence ||
        !upload.wait_for_fences ||
        !properties.minAccelerationStructureScratchOffsetAlignment ||
        batch_count > properties.maxInstanceCount ||
        batches.size() > 0x1000000u)
    {
        error = "level ray scene device capabilities or dispatch are incomplete";
        return false;
    }
    if (!wait_for_buffer_uploads(device, pool, upload, pending))
    {
        error = "level ray geometry uploads did not complete";
        return false;
    }

    // Submit and retire each build before the next one allocates scratch.
    // Packed levels can contain many batches; keeping every scratch buffer
    // alive until the TLAS completes can exhaust memory during level loading.
    const auto submit_build = [&](auto&& record) -> bool
    {
        return submit_ray_build(device, queue, pool, upload, record, error);
    };

    xr_vector<xr_unique_ptr<AccelerationStructure>> blas;
    blas.reserve(batch_count);
    xr_vector<uint32_t> batch_indices;
    batch_indices.reserve(batch_count);
    xr_vector<VkDeviceAddress> batch_addresses(batches.size());
    xr_vector<RayHitBatchInfo> hit_batches(batches.size());
    xr_vector<RayHitGeometryInfo> hit_geometries;
    for (size_t batch_index = 0; batch_index < batches.size(); ++batch_index)
    {
        const auto& batch = batches[batch_index];
        if (!valid_transform(batch.transform))
        {
            error = "level ray instance transform is singular or non-finite";
            return false;
        }
        if (batch.geometries.size() != batch.primitive_counts.size() ||
            batch.geometries.size() != batch.material_ids.size() ||
            batch.geometries.size() != batch.alpha_cutoffs.size() ||
            batch.geometries.size() != batch.texture_slots.size() ||
            batch.geometries.size() != batch.diffuse_texture_slots.size() ||
            batch.geometries.size() != batch.pbr_texture_slots.size() ||
            batch.geometries.size() != batch.metallic_texture_slots.size() ||
            batch.geometries.size() != batch.roughness_texture_slots.size() ||
            batch.geometries.size() != batch.ao_texture_slots.size() ||
            batch.geometries.size() != batch.normal_texture_slots.size() ||
            batch.geometries.size() != batch.normal_aux_texture_slots.size() ||
            (!batch.terrain_texture_slots.empty() && batch.geometries.size() != batch.terrain_texture_slots.size()) ||
            (!batch.terrain_scales.empty() && batch.geometries.size() != batch.terrain_scales.size()) ||
            (!batch.parallax_heights.empty() && batch.geometries.size() != batch.parallax_heights.size()) ||
            (!batch.material_flags.empty() && batch.geometries.size() != batch.material_flags.size()) ||
            batch.geometries.size() > UINT32_MAX ||
            hit_geometries.size() > UINT32_MAX - batch.geometries.size())
        {
            error = "level ray hit geometry metadata is inconsistent";
            return false;
        }
        auto& hit_batch = hit_batches[batch_index];
        hit_batch.first_geometry = static_cast<uint32_t>(hit_geometries.size());
        hit_batch.geometry_count = static_cast<uint32_t>(batch.geometries.size());
        copy_transform(hit_batch, batch.transform);
        for (size_t geometry_index = 0; geometry_index < batch.geometries.size(); ++geometry_index)
        {
            const auto& geometry = batch.geometries[geometry_index];
            const auto& triangles = geometry.geometry.triangles;
            if (geometry.geometryType != VK_GEOMETRY_TYPE_TRIANGLES_KHR ||
                triangles.vertexFormat != VK_FORMAT_R32G32B32_SFLOAT ||
                triangles.indexType != VK_INDEX_TYPE_UINT32 ||
                triangles.vertexStride > UINT32_MAX ||
                !triangles.vertexData.deviceAddress ||
                !triangles.indexData.deviceAddress)
            {
                error = "level ray hit geometry format is unsupported";
                return false;
            }
            RayHitGeometryInfo hit{};
            hit.vertices = triangles.vertexData.deviceAddress;
            hit.indices = triangles.indexData.deviceAddress;
            hit.vertex_stride = static_cast<uint32_t>(triangles.vertexStride);
            hit.max_vertex = triangles.maxVertex;
            hit.material_id = batch.material_ids[geometry_index];
            hit.material_flags = batch.material_flags.empty() ? 0u : batch.material_flags[geometry_index];
            hit.alpha_cutoff = batch.alpha_cutoffs[geometry_index];
            hit.texture_slot = batch.texture_slots[geometry_index];
            hit.diffuse_texture_slot = batch.diffuse_texture_slots[geometry_index];
            hit.pbr_texture_slot = batch.pbr_texture_slots[geometry_index];
            hit.metallic_texture_slot = batch.metallic_texture_slots[geometry_index];
            hit.roughness_texture_slot = batch.roughness_texture_slots[geometry_index];
            hit.ao_texture_slot = batch.ao_texture_slots[geometry_index];
            hit.normal_texture_slot = batch.normal_texture_slots[geometry_index];
            hit.normal_aux_texture_slot = batch.normal_aux_texture_slots[geometry_index];
            std::fill(std::begin(hit.terrain_texture_slots), std::end(hit.terrain_texture_slots), UINT32_MAX);
            if (!batch.terrain_texture_slots.empty())
                std::copy(batch.terrain_texture_slots[geometry_index].begin(), batch.terrain_texture_slots[geometry_index].end(),
                    std::begin(hit.terrain_texture_slots));
            hit.terrain_scale = batch.terrain_scales.empty() ? 1.f : batch.terrain_scales[geometry_index];
            hit.parallax_height = batch.parallax_heights.empty() ? 0.f : batch.parallax_heights[geometry_index];
            hit_geometries.push_back(hit);
        }
        if (batch.geometries.empty())
            continue;
        uint64_t primitives = 0;
        for (uint32_t count : batch.primitive_counts)
            primitives += count;
        if (batch.geometries.size() > properties.maxGeometryCount || primitives > properties.maxPrimitiveCount)
        {
            error = "level ray geometry exceeds acceleration structure limits";
            return false;
        }
        if (batch.external_blas)
        {
            batch_addresses[batch_index] = batch.external_blas;
            batch_indices.push_back(static_cast<uint32_t>(batch_index));
            continue;
        }
        auto structure = xr_make_unique<AccelerationStructure>();
        if (!structure->initialize(device, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, batch.geometries, batch.primitive_counts,
                VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR, properties.minAccelerationStructureScratchOffsetAlignment, memory, vk, error))
            return false;
        if (!submit_build(
                [&](VkCommandBuffer command)
                {
                    VkMemoryBarrier barrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
                    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                    barrier.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
                    rhi_commands::barriers(upload.cmd_pipeline_barrier, command, VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, 0, 1, &barrier, 0, nullptr, 0, nullptr);
                    return structure->record_build(command, batch.geometries, batch.primitive_counts, false, error);
                }))
            return false;
        structure->release_scratch();
        batch_addresses[batch_index] = structure->address();
        blas.push_back(std::move(structure));
        batch_indices.push_back(static_cast<uint32_t>(batch_index));
    }

    BufferResource hit_batch_buffer;
    BufferResource hit_geometry_buffer;
    const auto storage_usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    const auto host_memory = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    if (!hit_batch_buffer.initialize(device, hit_batches.size() * sizeof(hit_batches[0]), storage_usage, host_memory, memory, vk.buffers, error) ||
        !hit_batch_buffer.write(0, hit_batches.data(), hit_batches.size() * sizeof(hit_batches[0]), error) ||
        !hit_geometry_buffer.initialize(device, hit_geometries.size() * sizeof(hit_geometries[0]), storage_usage, host_memory, memory, vk.buffers, error) ||
        !hit_geometry_buffer.write(0, hit_geometries.data(), hit_geometries.size() * sizeof(hit_geometries[0]), error))
        return false;
    std::array<BufferResource, FRAME_SLOTS> transform_buffers;
    const xr_vector<RayTextureTransform> identity(hit_geometries.size());
    for (auto& buffer : transform_buffers)
        if (!buffer.initialize(device, identity.size() * sizeof(identity[0]), storage_usage, host_memory, memory, vk.buffers, error) ||
            !buffer.write(0, identity.data(), identity.size() * sizeof(identity[0]), error))
            return false;

    xr_vector<VkAccelerationStructureInstanceKHR> instances(batch_count);
    for (size_t i = 0; i < batch_count; ++i)
    {
        auto& instance = instances[i];
        instance.transform = batches[batch_indices[i]].transform;
        instance.instanceCustomIndex = batch_indices[i];
        instance.mask = 0xff;
        instance.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
        instance.accelerationStructureReference = batch_addresses[batch_indices[i]];
    }
    BufferResource instance_buffer;
    const VkBufferUsageFlags input_usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
    if (!instance_buffer.initialize(device, instances.size() * sizeof(instances[0]), input_usage,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, memory, vk.buffers, error) ||
        !instance_buffer.write(0, instances.data(), instances.size() * sizeof(instances[0]), error))
        return false;
    VkBufferDeviceAddressInfo address_info{ VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO };
    address_info.buffer = instance_buffer.handle();
    const VkDeviceAddress instance_address = vk.get_buffer_address(device, &address_info);
    if (!instance_address)
    {
        error = "level ray instance buffer device address unavailable";
        return false;
    }
    VkAccelerationStructureGeometryKHR top_geometry{ VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR };
    top_geometry.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    top_geometry.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    top_geometry.geometry.instances.data.deviceAddress = instance_address;
    auto tlas = xr_make_unique<AccelerationStructure>();
    if (!tlas->initialize(device, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, top_geometry, static_cast<uint32_t>(batch_count),
            VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR | (allow_transform_updates ? VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR : 0),
            properties.minAccelerationStructureScratchOffsetAlignment, memory, vk, error))
        return false;

    if (!submit_build(
            [&](VkCommandBuffer command)
            {
                VkMemoryBarrier build_barrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
                build_barrier.srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR | VK_ACCESS_HOST_WRITE_BIT;
                build_barrier.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
                rhi_commands::barriers(upload.cmd_pipeline_barrier, command, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_HOST_BIT,
                    VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, 0, 1, &build_barrier, 0, nullptr, 0, nullptr);
                if (!tlas->record_build(command, top_geometry, static_cast<uint32_t>(batch_count), false, error))
                    return false;
                VkMemoryBarrier ray_read_barrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
                ray_read_barrier.srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
                ray_read_barrier.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
                rhi_commands::barriers(upload.cmd_pipeline_barrier, command, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                    VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &ray_read_barrier, 0, nullptr, 0, nullptr);
                return true;
            }))
        return false;
    if (!allow_transform_updates)
        tlas->release_scratch();
    m_ray_blas = std::move(blas);
    m_ray_tlas = std::move(tlas);
    m_ray_instances = std::move(instance_buffer);
    m_hit_batches = std::move(hit_batch_buffer);
    m_hit_geometries = std::move(hit_geometry_buffer);
    m_texture_transforms = std::move(transform_buffers);
    m_hit_batch_count = hit_batches.size();
    m_hit_geometry_count = hit_geometries.size();
    m_instance_batch_indices = std::move(batch_indices);
    m_batch_blas_addresses = std::move(batch_addresses);
    if (allow_transform_updates)
    {
        m_instance_data = std::move(instances);
        m_batch_data = std::move(hit_batches);
        m_instance_address = instance_address;
        m_update_barrier = upload.cmd_pipeline_barrier;
        m_transform_updates = true;
    }
    error.clear();
    return true;
}

void LevelRayScene::destroy()
{
    m_ray_tlas.reset();
    m_ray_blas.clear();
    m_ray_instances.destroy();
    m_hit_batches.destroy();
    m_hit_geometries.destroy();
    for (auto& buffer : m_texture_transforms)
        buffer.destroy();
    m_hit_batch_count = 0;
    m_hit_geometry_count = 0;
    m_instance_batch_indices.clear();
    m_batch_blas_addresses.clear();
    m_instance_data.clear();
    m_batch_data.clear();
    m_instance_address = 0;
    m_update_barrier = nullptr;
    m_transform_updates = false;
}

bool LevelRayScene::record_transform_update(VkCommandBuffer command, const xr_vector<VkTransformMatrixKHR>& transforms, xr_string& error)
{
    if (!m_transform_updates || !command || transforms.size() != m_batch_data.size() || !m_ray_tlas || !m_instance_address || !m_update_barrier)
    {
        error = "ray scene does not support this transform update";
        return false;
    }
    for (const auto& transform : transforms)
        if (!valid_transform(transform))
        {
            error = "ray scene transform update is singular or non-finite";
            return false;
        }
    auto updated_batches = m_batch_data;
    auto updated_instances = m_instance_data;
    for (size_t i = 0; i < transforms.size(); ++i)
        copy_transform(updated_batches[i], transforms[i]);
    for (size_t i = 0; i < updated_instances.size(); ++i)
        updated_instances[i].transform = transforms[m_instance_batch_indices[i]];
    if (!m_ray_instances.write(0, updated_instances.data(), updated_instances.size() * sizeof(updated_instances[0]), error) ||
        !m_hit_batches.write(0, updated_batches.data(), updated_batches.size() * sizeof(updated_batches[0]), error))
        return false;
    VkMemoryBarrier before{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
    before.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    before.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR | VK_ACCESS_SHADER_READ_BIT;
    rhi_commands::barriers(m_update_barrier, command,
        VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
        VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &before, 0, nullptr, 0, nullptr);
    VkAccelerationStructureGeometryKHR geometry{ VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR };
    geometry.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    geometry.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    geometry.geometry.instances.data.deviceAddress = m_instance_address;
    if (!m_ray_tlas->record_build(command, geometry, static_cast<uint32_t>(updated_instances.size()), true, error))
        return false;
    VkMemoryBarrier after{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
    after.srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    after.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
    rhi_commands::barriers(m_update_barrier, command, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &after,
        0, nullptr, 0, nullptr);
    m_batch_data = std::move(updated_batches);
    m_instance_data = std::move(updated_instances);
    error.clear();
    return true;
}

bool LevelRayScene::write_texture_transforms(uint32_t slot, const xr_vector<RayTextureTransform>& transforms, xr_string& error) const
{
    if (slot >= FRAME_SLOTS || transforms.size() != m_hit_geometry_count || transforms.empty())
    {
        error = "ray texture transform count or frame slot is invalid";
        return false;
    }
    return m_texture_transforms[slot].write(0, transforms.data(), transforms.size() * sizeof(transforms[0]), error);
}

bool FrameRayScenes::Slot::live() const
{
    return valid &&
        std::none_of(owners.begin(), owners.end(),
            [](const auto& owner)
            {
                return owner.expired();
            });
}

void FrameRayScenes::invalidate(uint32_t index)
{
    if (index < m_slots.size())
        m_slots[index].valid = false;
}

void FrameRayScenes::complete(uint32_t index)
{
    if (index >= m_slots.size())
        return;
    auto& frame = m_slots[index];
    frame.leases.clear();
    if (!frame.live() && frame.scene.handle())
        discard(index);
}

bool FrameRayScenes::prepare(uint32_t slot, uint64_t topology_revision, VkCommandBuffer command, VkDevice device, VkQueue queue, VkCommandPool pool,
    const VkPhysicalDeviceMemoryProperties& memory, const BufferUploadDispatch& upload, xr_vector<PendingBufferUpload>& pending,
    const xr_vector<RayGeometryBatch>& batches, const AccelerationStructureDispatch& dispatch,
    const VkPhysicalDeviceAccelerationStructurePropertiesKHR& properties, xr_string& error, bool force_update)
{
    if (slot >= m_slots.size() || !command || batches.empty())
    {
        error = "frame ray scene needs a valid slot, command and geometry";
        return false;
    }
    for (const auto& batch : batches)
        if (!batch.geometries.empty() && !batch.external_blas)
        {
            error = "frame ray scene requires retained external BLAS inputs";
            return false;
        }
    auto& frame = m_slots[slot];
    xr_vector<VkTransformMatrixKHR> transforms;
    transforms.reserve(batches.size());
    for (const auto& batch : batches)
        transforms.push_back(batch.transform);
    // A recycled device address alone cannot identify a previous BLAS.
    bool rebuild = !frame.live() || frame.revision != topology_revision;
    size_t owner_index = 0;
    for (const auto& batch : batches)
    {
        if (!batch.external_owner)
            continue;
        if (owner_index >= frame.owners.size() || frame.owners[owner_index].lock() != batch.external_owner)
            rebuild = true;
        ++owner_index;
    }
    rebuild |= owner_index != frame.owners.size();
    if (rebuild)
        frame.owners.clear();
    frame.leases.clear();
    for (const auto& batch : batches)
    {
        if (!batch.external_owner)
            continue;
        frame.leases.push_back(batch.external_owner);
        if (rebuild)
            frame.owners.push_back(batch.external_owner);
    }
    if (rebuild)
    {
        frame.valid = false;
        if (!frame.scene.build(device, queue, pool, memory, upload, pending, batches, dispatch, properties, error, true))
            return false;
        if (!frame.scene.handle())
        {
            error = "frame ray scene has no nonempty geometry";
            return false;
        }
        frame.revision = topology_revision;
        frame.transforms = std::move(transforms);
        frame.valid = true;
        if (force_update && !frame.scene.record_transform_update(command, frame.transforms, error))
        {
            frame.valid = false;
            return false;
        }
        error.clear();
        return true;
    }
    if (transforms.size() != frame.transforms.size())
    {
        error = "frame ray scene topology changed without a revision";
        return false;
    }
    bool changed = false;
    for (size_t i = 0; i < transforms.size(); ++i)
        changed |= std::memcmp(&transforms[i], &frame.transforms[i], sizeof(transforms[i])) != 0;
    if (changed || force_update)
    {
        if (!frame.scene.record_transform_update(command, transforms, error))
        {
            frame.valid = false;
            return false;
        }
        frame.transforms = std::move(transforms);
    }
    error.clear();
    return true;
}

const LevelRayScene* FrameRayScenes::scene(uint32_t slot) const
{
    return slot < m_slots.size() && m_slots[slot].live() ? &m_slots[slot].scene : nullptr;
}

void FrameRayScenes::discard(uint32_t index)
{
    if (index >= m_slots.size())
        return;
    auto& slot = m_slots[index];
    slot.scene.destroy();
    slot.transforms.clear();
    slot.leases.clear();
    slot.owners.clear();
    slot.valid = false;
    slot.revision = 0;
}

void FrameRayScenes::destroy()
{
    for (uint32_t i = 0; i < m_slots.size(); ++i)
        discard(i);
}
} // namespace xray::render::vulkan
