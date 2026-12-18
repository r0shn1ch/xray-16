// Included inside nvrhi::vulkan in the generated Vulkan backend.
// This scope is confined to the synchronous setGraphicsState call and
// never stores a pointer to a draw page in a submitted command list.
static thread_local SubpassBindings* inheritedBindings;

void setSubpassState(ICommandList& list, const GraphicsState& state, SubpassBindings& bindings)
{
    struct Restore
    {
        SubpassBindings* previous;
        ~Restore() { inheritedBindings = previous; }
    } restore{inheritedBindings};
    inheritedBindings = &bindings;
    list.setGraphicsState(state);
}

// A sparse update replaces only the specified slots. A change to a dynamic
// offset must issue a bind even when the descriptor handle stays the same.
static void bindSubpassSets(TrackedCommandBuffer& tracked, vk::PipelineLayout layout,
    const BindingSetVector& sets, SubpassBindings& bindings)
{
    vk::DescriptorSet handles[c_MaxBindingLayouts];
    uint32_t offsets[c_MaxBindingLayouts];
    const uint32_t end = uint32_t(sets.size());
    for (uint32_t slot = 0; slot < end;)
    {
        if (!sets[slot])
        {
            ++slot;
            continue;
        }
        const uint32_t first = slot;
        uint32_t count = 0;
        do
        {
            const auto* desc = sets[slot]->getDesc();
            const auto* set = desc ? checked_cast<BindingSet*>(sets[slot]) : nullptr;
            assert(!set || set->volatileConstantBuffers.empty());
            const VkDescriptorSet handle = set ? set->descriptorSet : checked_cast<DescriptorTable*>(sets[slot])->descriptorSet;
            if (!desc || desc->trackLiveness)
            {
                auto& retained = bindings.setEntry(handle);
                if (retained.binding != sets[slot])
                {
                    tracked.referencedResources.push_back(sets[slot]);
                    retained = {handle, sets[slot]};
                }
            }
            handles[slot - first] = handle;
            if (bindings.dynamicMask & (1u << slot))
                offsets[count++] = bindings.offsets[slot];
            ++slot;
        } while (slot < end && sets[slot]);
        tracked.cmdBuf.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, layout, first,
            slot - first, handles, count, count ? offsets : nullptr);
    }
}
