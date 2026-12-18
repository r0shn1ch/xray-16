// Included in CommandList::setGraphicsState. The graph supplies the
// framebuffer, dynamic viewport and barriers for inherited passes. Keep the
// regular path when switching domains or when NVRHI owns any of that state.
if (groupedBuffers && !fb && !m_EnableAutomaticBarriers &&
    !m_CurrentGraphicsState.framebuffer && !m_CurrentComputeState.pipeline &&
    !m_CurrentMeshletState.pipeline && !m_CurrentRayTracingState.shaderTable &&
    state.viewport.viewports.empty() && state.viewport.scissorRects.empty() &&
    !state.shadingRateState.enabled && !m_AnyVolatileBufferWrites &&
    !pso->desc.renderState.depthStencilState.dynamicStencilRef &&
    !pso->usesBlendConstants && !anyBarriers())
{
    auto& dst = m_CurrentGraphicsState;
    const auto cmd = m_CurrentCmdBuf->cmdBuf;
    if (dst.pipeline != state.pipeline)
    {
        cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, pso->pipeline);
        const VkPipeline handle = pso->pipeline;
        auto& retained = inheritedBindings->entry(handle);
        if (retained.pipeline != state.pipeline)
        {
            m_CurrentCmdBuf->referencedResources.push_back(state.pipeline);
            retained = {handle, state.pipeline};
        }
        dst.pipeline = state.pipeline;
        m_CurrentPipelineLayout = pso->pipelineLayout;
        m_CurrentPushConstantsVisibility = pso->pushConstantVisibility;
    }
    // A sparse update does not describe the complete table. Force the
    // next ordinary state to repopulate its own bindings and viewport.
    dst.bindings.resize(0);
    dst.viewport.viewports.resize(0);
    dst.viewport.scissorRects.resize(0);
    if (!state.bindings.empty())
        bindSubpassSets(*m_CurrentCmdBuf, pso->pipelineLayout, state.bindings, *inheritedBindings);

    if (dst.indexBuffer != state.indexBuffer)
    {
        dst.indexBuffer = state.indexBuffer;
        if (dst.indexBuffer.buffer)
            cmd.bindIndexBuffer(checked_cast<Buffer*>(dst.indexBuffer.buffer)->buffer, dst.indexBuffer.offset,
                dst.indexBuffer.format == Format::R16_UINT ? vk::IndexType::eUint16 : vk::IndexType::eUint32);
    }
    // Imported streams are dense and ordered by slot. Update just the
    // changed span in a single traversal while keeping the public cache valid.
    const auto size = state.vertexBuffers.size();
    const auto previous = dst.vertexBuffers.size();
    dst.vertexBuffers.resize(size);
    uint32_t first = uint32_t(size), end = 0;
    vk::Buffer handles[c_MaxVertexAttributes];
    vk::DeviceSize offsets[c_MaxVertexAttributes];
    for (uint32_t slot = 0; slot < size; ++slot)
    {
        const auto& src = state.vertexBuffers[slot];
        assert(src.slot == slot);
        if (slot >= previous || dst.vertexBuffers[slot] != src)
        {
            dst.vertexBuffers[slot] = src;
            first = std::min(first, slot);
            end = slot + 1;
        }
        if (slot >= first)
        {
            handles[slot] = checked_cast<Buffer*>(src.buffer)->buffer;
            offsets[slot] = src.offset;
        }
    }
    if (end)
        cmd.bindVertexBuffers(first, end - first, handles + first, offsets + first);
    dst.indirectParams = state.indirectParams;
    dst.indirectCountBuffer = state.indirectCountBuffer;
    return;
}
