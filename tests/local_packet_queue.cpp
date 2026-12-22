#include "xrNetServer/stdafx.h"
#include "xrNetServer/empty/NET_Client.h"

#undef NDEBUG
#include <cassert>

namespace
{
void check_queue()
{
    INetQueue queue;
    NET_Packet packet;
    packet.w_begin(1);
    packet.w_u32(42);
    packet.timeReceive = 17;
    auto* first = queue.Create(packet);
    packet.B.count = 0;
    queue.LockQ();
    assert(queue.Retreive() == first && first->timeReceive == 17);
    u16 type{};
    first->r_begin(type);
    assert(type == 1 && first->r_u32() == 42);
    queue.Release();
    assert(!queue.Retreive());
    auto* reused = queue.Create();
    assert(reused == first);
    assert(reused->B.count == 0 && reused->r_pos == 0 && reused->timeReceive == 0);
    assert(!reused->inistream && reused->w_allow);
    queue.Release();

    // Drain more messages than the idle pool holds, in their original order.
    for (unsigned pass = 0; pass < 3; ++pass)
    {
        for (u32 id = 0; id < 512; ++id)
            queue.Create()->w_u32(id);
        for (u32 id = 0; id < 512; ++id)
        {
            auto* next = queue.Retreive();
            assert(next && next->r_u32() == id);
            queue.Release();
        }
        assert(!queue.Retreive());
    }
    queue.UnlockQ();
}
} // namespace

int main()
{
    Core.Initialize("local_packet_queue_test", nullptr, false);
    check_queue();
    Core._destroy();
}
