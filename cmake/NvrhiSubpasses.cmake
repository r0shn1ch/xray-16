# NVRHI's general state path copies all 16 viewports and all 16 vertex
# bindings even in an inherited render pass. Specialize the pinned source
# inside the build tree. Never modify a shared FetchContent checkout.
function(xray_nvrhi_subpasses)
    set(original "${xray_nvrhi_SOURCE_DIR}/src/vulkan/vulkan-graphics.cpp")
    set(generated "${CMAKE_CURRENT_BINARY_DIR}/nvrhi-subpasses.cpp")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${original}")
    file(READ "${original}" graphics)
    set(entry "    void CommandList::setGraphicsState(const GraphicsState& state)")
    set(bind "        if (arraysAreDifferent(m_CurrentGraphicsState.bindings, state.bindings) || m_AnyVolatileBufferWrites)")
    string(FIND "${graphics}" "${entry}" entry_position)
    string(FIND "${graphics}" "${bind}" bind_position)
    if(entry_position LESS 0 OR bind_position LESS 0)
        message(FATAL_ERROR "Review NVRHI subpass descriptor binding for this revision")
    endif()
    string(REPLACE "${entry}" "#include \"NvrhiSubpassBindings.inl\"\n${entry}" graphics "${graphics}")
    string(REPLACE "${bind}" [=[
        if (inheritedBindings)
        {
            bindSubpassSets(*m_CurrentCmdBuf, pso->pipelineLayout, state.bindings, *inheritedBindings);
        }
        else if (arraysAreDifferent(m_CurrentGraphicsState.bindings, state.bindings) || m_AnyVolatileBufferWrites)]=] graphics "${graphics}")
    # Inherited geometry uses only buffers from the import table. Replace
    # per-draw reference churn with one owner on the tracked command buffer.
    # Standalone NVRHI graphics and ScenePass still track individual buffers.
    set(marker "        Framebuffer* fb = checked_cast<Framebuffer*>(state.framebuffer);")
    string(FIND "${graphics}" "${marker}" position)
    if(position LESS 0)
        message(FATAL_ERROR "Review NVRHI subpass buffer ownership for this revision")
    endif()
    string(REPLACE "${marker}" "${marker}
        const bool groupedBuffers = inheritedBindings && inheritedBindings->bufferTable;
        if (groupedBuffers && !inheritedBindings->retained)
        {
            m_CurrentCmdBuf->referencedResources.push_back(inheritedBindings->bufferTable);
            inheritedBindings->retained = true;
        }
#include \"NvrhiSubpassState.inl\"" graphics "${graphics}")
    foreach(buffer IN ITEMS state.indexBuffer.buffer binding.buffer state.indirectParams state.indirectCountBuffer)
        set(reference "m_CurrentCmdBuf->referencedResources.push_back(${buffer});")
        string(FIND "${graphics}" "${reference}" position)
        if(position LESS 0)
            message(FATAL_ERROR "Review NVRHI graphics reference to ${buffer}")
        endif()
        string(REPLACE "${reference}" "if (!groupedBuffers) ${reference}" graphics "${graphics}")
    endforeach()
    set(marker "        m_CurrentGraphicsState = state;")
    string(FIND "${graphics}" "${marker}" position)
    if(position LESS 0)
        message(FATAL_ERROR "Review NVRHI inherited-pass state tracking for this revision")
    endif()
    string(REPLACE "${marker}" [=[
        if (!fb && !m_EnableAutomaticBarriers && !state.shadingRateState.enabled &&
            !m_CurrentMeshletState.pipeline && !m_CurrentComputeState.pipeline &&
            !m_CurrentRayTracingState.shaderTable)
        {
            auto& dst = m_CurrentGraphicsState;
            dst.pipeline = state.pipeline;
            dst.framebuffer = nullptr;
            const auto copyActive = [](auto& dstItems, const auto& srcItems) {
                dstItems.resize(srcItems.size());
                std::copy(srcItems.begin(), srcItems.end(), dstItems.begin());
            };
            copyActive(dst.viewport.viewports, state.viewport.viewports);
            copyActive(dst.viewport.scissorRects, state.viewport.scissorRects);
            dst.shadingRateState = state.shadingRateState;
            dst.blendConstantColor = state.blendConstantColor;
            dst.dynamicStencilRefValue = state.dynamicStencilRefValue;
            copyActive(dst.bindings, state.bindings);
            copyActive(dst.vertexBuffers, state.vertexBuffers);
            dst.indexBuffer = state.indexBuffer;
            dst.indirectParams = state.indirectParams;
            dst.indirectCountBuffer = state.indirectCountBuffer;
            m_AnyVolatileBufferWrites = false;
            return;
        }
        m_CurrentGraphicsState = state;]=] graphics "${graphics}")
    string(REPLACE "if(!m_CurrentGraphicsState.framebuffer)" "if(fb && !m_CurrentGraphicsState.framebuffer)" graphics "${graphics}")
    # Keep the regular NVRHI path for dynamic rendering. Legacy render passes
    # carry the attachment formats and subpass compatibility on older devices.
    set(marker "    GraphicsPipelineHandle Device::createGraphicsPipeline(const GraphicsPipelineDesc& desc, FramebufferInfo const& fbinfo)")
    string(FIND "${graphics}" "${marker}" method)
    string(FIND "${graphics}" ".setPNext(&renderingInfo)" chain)
    if(method LESS 0 OR chain LESS 0)
        message(FATAL_ERROR "Review NVRHI render pass creation for this revision")
    endif()
    string(REPLACE "${marker}" [=[
    static thread_local SubpassInfo inherited{};

    GraphicsPipelineHandle createSubpassPipeline(nvrhi::IDevice& device, const SubpassInfo& pass,
        const GraphicsPipelineDesc& desc, const FramebufferInfo& info)
    {
        struct Restore
        {
            SubpassInfo previous;
            ~Restore() { inherited = previous; }
        } restore{inherited};
        inherited = pass;
        return device.createGraphicsPipeline(desc, info);
    }

    GraphicsPipelineHandle Device::createGraphicsPipeline(const GraphicsPipelineDesc& desc, FramebufferInfo const& fbinfo)]=] graphics "${graphics}")
    string(REPLACE ".setPNext(&renderingInfo)" ".setRenderPass(inherited.pass).setSubpass(inherited.index).setPNext(inherited.pass ? nullptr : &renderingInfo)" graphics "${graphics}")
    # Fractional depth bias and split push ranges are used by shadows and water.
    string(REPLACE "float(rasterState.depthBias)" "(inherited.pass ? inherited.depthBias : float(rasterState.depthBias))" graphics "${graphics}")
    string(REPLACE "createGraphicsPipelines(m_Context.pipelineCache," "createGraphicsPipelines(inherited.cache ? vk::PipelineCache(inherited.cache) : m_Context.pipelineCache," graphics "${graphics}")
    string(REPLACE "        res = createPipelineLayout(" [=[
        if (inherited.splitConstants)
        {
            const vk::PipelineLayoutCreateInfo split(*inherited.splitConstants);
            res = m_Context.device.createPipelineLayout(&split, m_Context.allocationCallbacks, &pso->pipelineLayout);
        }
        else res = createPipelineLayout(]=] graphics "${graphics}")
    string(REPLACE "#include \"vulkan-backend.h\"" "#include \"vulkan-backend.h\"\n#include \"NvrhiSubpass.h\"" graphics "${graphics}")
    target_include_directories(nvrhi_vk PRIVATE "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../src/Layers/xrRenderVK")
    file(CONFIGURE OUTPUT "${generated}" CONTENT "${graphics}" @ONLY)
    set_source_files_properties("${original}" TARGET_DIRECTORY nvrhi_vk PROPERTIES HEADER_FILE_ONLY TRUE)
    target_sources(nvrhi_vk PRIVATE "${generated}")
    target_include_directories(nvrhi_vk PRIVATE "${xray_nvrhi_SOURCE_DIR}/src/vulkan")
endfunction()
xray_nvrhi_subpasses()

# Retain the graph's exact image usages and memory policy on mobile GPUs.
function(xray_nvrhi_frame_textures)
    set(original "${xray_nvrhi_SOURCE_DIR}/src/vulkan/vulkan-texture.cpp")
    set(generated "${CMAKE_CURRENT_BINARY_DIR}/nvrhi-frame-textures.cpp")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${original}")
    file(READ "${original}" textures)
    set(entry "    TextureHandle Device::createTexture(const TextureDesc& desc)\n    {")
    string(FIND "${textures}" "${entry}" position)
    if(position LESS 0)
        message(FATAL_ERROR "Review frame image allocation for this NVRHI revision")
    endif()
    string(REPLACE "${entry}" "${entry}\n#include \"NvrhiFrameTexture.inl\"" textures "${textures}")
    string(PREPEND textures "#include \"NvrhiFrameTexture.h\"\n")
    file(CONFIGURE OUTPUT "${generated}" CONTENT "${textures}" @ONLY)
    set_source_files_properties("${original}" TARGET_DIRECTORY nvrhi_vk PROPERTIES HEADER_FILE_ONLY TRUE)
    target_sources(nvrhi_vk PRIVATE "${generated}")
endfunction()
xray_nvrhi_frame_textures()

# The frame pool owns secondary buffers and their begin/end inheritance.
# Only borrow an already recording buffer for an opaque worker's draw list.
function(xray_nvrhi_secondary)
    set(original "${xray_nvrhi_SOURCE_DIR}/src/vulkan/vulkan-commandlist.cpp")
    set(generated "${CMAKE_CURRENT_BINARY_DIR}/nvrhi-secondary.cpp")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${original}")
    file(READ "${original}" commands)
    set(entry "    void CommandList::open()\n    {")
    string(FIND "${commands}" "${entry}" position)
    if(position LESS 0)
        message(FATAL_ERROR "Review secondary command list recording for this NVRHI revision")
    endif()
    string(REPLACE "${entry}" [=[
    static thread_local VkCommandBuffer secondaryBuffer;

    void openSecondary(ICommandList& list, VkCommandBuffer command)
    {
        assert(command && !secondaryBuffer);
        secondaryBuffer = command;
        list.open();
        secondaryBuffer = VK_NULL_HANDLE;
    }

    void CommandList::open()
    {
        if (secondaryBuffer)
        {
            // No queue submission or self-reference. The worker keeps this list
            // and its resource references alive until the primary fence signals.
            m_CurrentCmdBuf = std::make_shared<TrackedCommandBuffer>(m_Context);
            m_CurrentCmdBuf->cmdBuf = secondaryBuffer;
            clearState();
            return;
        }]=] commands "${commands}")
    file(CONFIGURE OUTPUT "${generated}" CONTENT "${commands}" @ONLY)
    set_source_files_properties("${original}" TARGET_DIRECTORY nvrhi_vk PROPERTIES HEADER_FILE_ONLY TRUE)
    target_sources(nvrhi_vk PRIVATE "${generated}")
endfunction()
xray_nvrhi_secondary()

# Keep the lifecycle of legacy Vulkan render passes on the command list.
# All lists returned by this device use the same extended implementation.
function(xray_nvrhi_pass_lists)
    set(original "${xray_nvrhi_SOURCE_DIR}/src/vulkan/vulkan-device.cpp")
    set(generated "${CMAKE_CURRENT_BINARY_DIR}/nvrhi-pass-lists.cpp")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${original}")
    file(READ "${original}" device)
    set(entry "    CommandListHandle Device::createCommandList(const CommandListParameters& params)")
    set(factory "new CommandList(this, m_Context, params)")
    string(FIND "${device}" "${entry}" method)
    string(FIND "${device}" "${factory}" allocation)
    if(method LESS 0 OR allocation LESS 0)
        message(FATAL_ERROR "Review NVRHI Vulkan command list creation for this revision")
    endif()
    string(REPLACE "${entry}" "#include \"NvrhiPassList.inl\"\n${entry}" device "${device}")
    string(REPLACE "${factory}" "new RenderCommandList(this, m_Context, params)" device "${device}")
    string(REPLACE "#include \"vulkan-backend.h\"" "#include \"vulkan-backend.h\"\n#include \"NvrhiSubpass.h\"" device "${device}")
    file(CONFIGURE OUTPUT "${generated}" CONTENT "${device}" @ONLY)
    set_source_files_properties("${original}" TARGET_DIRECTORY nvrhi_vk PROPERTIES HEADER_FILE_ONLY TRUE)
    target_sources(nvrhi_vk PRIVATE "${generated}")
endfunction()
xray_nvrhi_pass_lists()
