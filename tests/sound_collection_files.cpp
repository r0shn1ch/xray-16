#include "xrGame/sound_collection_files.h"

#include <cassert>
#include <set>

namespace
{
struct File
{
    std::string_view name;
};
}

int main()
{
    using xray::sound::collect_variants;
    constexpr File files[]{
        { "attack10.ogg" }, { "attack2.ogg" }, { "attack.ogg" }, { "attack0.ogg" }, { "attack12.ogg" },
        { "attack1a.ogg" }, { "attack04.ogg" }, { "attack-1.ogg" }, { "attack+3.ogg" }, { "attack1.ogg.bak" },
        { "attack1.wav" }, { "attack4294967296.ogg" }, { "attackOther7.ogg" }, { "otherattack8.ogg" },
    };
    std::set<std::uint32_t> indices;
    assert(collect_variants(files, "attack", 12, indices));
    assert((indices == std::set<std::uint32_t>{ 0, 2, 10 }));

    // Lowercase and loose variants augment the same collection without changing sound IDs.
    constexpr File extra[]{ { "attack2.ogg" }, { "attack11.ogg" } };
    assert(!collect_variants(extra, "attack", 12, indices));
    assert((indices == std::set<std::uint32_t>{ 0, 2, 10, 11 }));
    indices.clear();
    assert(collect_variants(files, "attack", 0, indices));
    assert(indices.empty());
    assert(!collect_variants(files, "missing", 100, indices));
    assert(indices.empty());
    assert(!collect_variants(files, "attackOther", 8, indices));
    assert((indices == std::set<std::uint32_t>{ 7 }));
}
